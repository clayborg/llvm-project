//===-- ObjectContainerLLVMOffloadBinary.cpp ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ObjectContainerLLVMOffloadBinary.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/DataExtractor.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/Twine.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Object/OffloadBinary.h"
#include "llvm/Support/Chrono.h"
#include <mutex>

using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE(ObjectContainerLLVMOffloadBinary)

void ObjectContainerLLVMOffloadBinary::Initialize() {
  PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                GetPluginDescriptionStatic(), CreateInstance,
                                GetModuleSpecifications, nullptr);
}

void ObjectContainerLLVMOffloadBinary::Terminate() {
  PluginManager::UnregisterPlugin(CreateInstance);
}

ObjectContainerLLVMOffloadBinary::ObjectContainerLLVMOffloadBinary(
    const ModuleSP &module_sp, DataBufferSP &data_sp,
    lldb::offset_t data_offset, const FileSpec *file,
    lldb::offset_t file_offset, lldb::offset_t length)
    : ObjectContainer(module_sp, file, file_offset, length, data_sp,
                      data_offset) {}

ObjectContainerLLVMOffloadBinary::~ObjectContainerLLVMOffloadBinary() = default;

static bool IsELF(llvm::StringRef bytes) {
  switch (llvm::identify_magic(bytes)) {
  case llvm::file_magic::elf:
  case llvm::file_magic::elf_relocatable:
  case llvm::file_magic::elf_executable:
  case llvm::file_magic::elf_shared_object:
  case llvm::file_magic::elf_core:
    return true;
  default:
    return false;
  }
}

static bool IsELF(const DataExtractor &data) {
  return IsELF(llvm::StringRef(
      reinterpret_cast<const char *>(data.GetDataStart()), data.GetByteSize()));
}

static ArchSpec GetImageArch(const llvm::object::OffloadBinary &binary) {
  ArchSpec arch(binary.getTriple());
  // LLDB names an AMDGPU processor in a fifth triple component, the same way
  // clang offload bundle IDs do: "amdgcn-amd-amdhsa--gfx950".
  if (arch.GetTriple().isAMDGPU() && !binary.getArch().empty())
    arch.SetTriple((binary.getTriple() + "--" + binary.getArch()).str());
  return arch;
}

bool ObjectContainerLLVMOffloadBinary::FindEntries(
    const FileSpec &file, std::vector<Entry> &entries) {
  std::string path = file.GetPath();
  if (path.empty())
    return false;

  // Module loads ask for the specs of the same file many times, so cache the
  // parse per file, as ObjectContainerClangOffloadBundle does. Keyed by path
  // and checked against the modification time.
  struct CacheValue {
    llvm::sys::TimePoint<> mod_time;
    std::vector<Entry> entries;
  };
  static std::mutex cache_mutex;
  static llvm::StringMap<CacheValue> cache;

  llvm::sys::TimePoint<> mod_time =
      FileSystem::Instance().GetModificationTime(file);

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(path);
    if (it != cache.end() && it->second.mod_time == mod_time) {
      entries = it->second.entries;
      return !entries.empty();
    }
  }

  auto parse = [&path]() -> std::vector<Entry> {
    std::vector<Entry> result;
    auto obj_or_err = llvm::object::ObjectFile::createObjectFile(path);
    if (!obj_or_err) {
      llvm::consumeError(obj_or_err.takeError());
      return result;
    }
    const auto *elf = llvm::dyn_cast<llvm::object::ELFObjectFileBase>(
        obj_or_err->getBinary());
    if (!elf)
      return result;

    const char *file_start = elf->getData().data();
    for (const llvm::object::ELFSectionRef section : elf->sections()) {
      if (section.getType() != llvm::ELF::SHT_LLVM_OFFLOADING)
        continue;
      llvm::Expected<llvm::StringRef> contents = section.getContents();
      if (!contents) {
        llvm::consumeError(contents.takeError());
        continue;
      }

      // The section holds one offload binary per image, back to back.
      llvm::StringRef rest = *contents;
      while (!rest.empty()) {
        auto binary_or_err = llvm::object::OffloadBinary::create(
            llvm::MemoryBufferRef(rest, path));
        if (!binary_or_err) {
          llvm::consumeError(binary_or_err.takeError());
          break;
        }
        const llvm::object::OffloadBinary &binary = **binary_or_err;
        const uint64_t binary_size = binary.getSize();
        llvm::StringRef image = binary.getImage();
        const uint64_t image_start = image.data() - rest.data();
        // Skip an image that runs past its offload binary, and images that
        // aren't object files, such as LLVM bitcode.
        if (image_start <= binary_size &&
            image.size() <= binary_size - image_start && IsELF(image)) {
          Entry entry;
          entry.arch = GetImageArch(binary);
          entry.offset = image.data() - file_start;
          entry.size = image.size();
          if (entry.arch.IsValid())
            result.push_back(std::move(entry));
        }
        rest = rest.drop_front(binary_size);
      }
    }
    return result;
  };

  std::vector<Entry> parsed = parse();

  // Cache empty results too, so other files aren't parsed again.
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    cache[path] = CacheValue{mod_time, parsed};
  }

  entries = std::move(parsed);
  return !entries.empty();
}

ObjectContainer *ObjectContainerLLVMOffloadBinary::CreateInstance(
    const lldb::ModuleSP &module_sp, DataBufferSP &data_sp,
    lldb::offset_t data_offset, const FileSpec *file,
    lldb::offset_t file_offset, lldb::offset_t length) {
  if (!data_sp || !file || file_offset != 0)
    return nullptr;

  DataExtractor data;
  data.SetData(data_sp, data_offset, length);
  if (!IsELF(data))
    return nullptr;

  auto container_up = std::make_unique<ObjectContainerLLVMOffloadBinary>(
      module_sp, data_sp, data_offset, file, file_offset, length);
  if (!container_up->ParseHeader())
    return nullptr;

  return container_up.release();
}

bool ObjectContainerLLVMOffloadBinary::ParseHeader() {
  m_entries.clear();
  return FindEntries(m_file, m_entries);
}

size_t ObjectContainerLLVMOffloadBinary::GetNumArchitectures() const {
  return m_entries.size();
}

bool ObjectContainerLLVMOffloadBinary::GetArchitectureAtIndex(
    uint32_t idx, ArchSpec &arch) const {
  if (idx >= m_entries.size())
    return false;
  arch = m_entries[idx].arch;
  return true;
}

size_t ObjectContainerLLVMOffloadBinary::GetModuleSpecifications(
    const FileSpec &file, DataBufferSP &data_sp, lldb::offset_t data_offset,
    lldb::offset_t file_offset, lldb::offset_t file_size,
    ModuleSpecList &specs) {
  // The entries are offsets in the whole file, so only list them for it.
  if (!data_sp || file_offset != 0)
    return 0;

  DataExtractor data;
  data.SetData(data_sp, data_offset, file_size);
  if (!IsELF(data))
    return 0;

  std::vector<Entry> entries;
  if (!FindEntries(file, entries))
    return 0;

  for (const Entry &entry : entries) {
    ModuleSpec spec(file, entry.arch);
    spec.SetObjectOffset(entry.offset);
    spec.SetObjectSize(entry.size);
    specs.Append(spec);
  }
  return entries.size();
}

ObjectFileSP
ObjectContainerLLVMOffloadBinary::GetObjectFile(const FileSpec *file) {
  ModuleSP module_sp(GetModule());
  if (!module_sp)
    return {};

  ArchSpec arch = module_sp->GetArchitecture();
  if (!arch.IsValid()) {
    arch = Target::GetDefaultArchitecture();
    if (!arch.IsValid())
      arch.SetTriple(LLDB_ARCH_DEFAULT);
  }

  for (int pass = 0; pass < 2; ++pass) {
    for (const Entry &entry : m_entries) {
      bool match = (pass == 0) ? arch.IsExactMatch(entry.arch)
                               : arch.IsCompatibleMatch(entry.arch);
      if (match) {
        DataBufferSP data_sp;
        lldb::offset_t data_offset = 0;
        return ObjectFile::FindPlugin(module_sp, file, entry.offset, entry.size,
                                      data_sp, data_offset);
      }
    }
  }

  return {};
}
