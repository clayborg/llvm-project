//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProcessNVGPUCore.h"
#include "CudbgEntryParser.h"
#include "SectionUtils.h"
#include "ThreadNVGPUCore.h"

#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Target/ABI.h"
#include "lldb/Target/MemoryRegionInfo.h"
#include "lldb/Target/Platform.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/NVGPU/CUDAAddressSpaces.h"
#include "lldb/Utility/NVGPU/CubinName.h"
#include "lldb/Utility/NVGPU/CubinSections.h"
#include "lldb/Utility/NVGPU/NVGPUSectionID.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/Threading.h"

using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE(ProcessNVGPUCore)

llvm::StringRef ProcessNVGPUCore::GetPluginDescriptionStatic() {
  return "NVIDIA GPU core dump plug-in.";
}

void ProcessNVGPUCore::Initialize() {
  static llvm::once_flag g_once_flag;
  llvm::call_once(g_once_flag, []() {
    PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                  GetPluginDescriptionStatic(), CreateInstance);
  });
}

void ProcessNVGPUCore::Terminate() {
  PluginManager::UnregisterPlugin(ProcessNVGPUCore::CreateInstance);
}

ProcessSP ProcessNVGPUCore::CreateInstance(TargetSP target_sp,
                                           ListenerSP listener_sp,
                                           const FileSpec *crash_file,
                                           bool can_connect) {
  if (!crash_file || can_connect)
    return nullptr;

  const size_t header_size = sizeof(llvm::ELF::Elf64_Ehdr);
  DataBufferSP data_sp = FileSystem::Instance().CreateDataBuffer(
      crash_file->GetPath(), header_size, 0);
  if (!data_sp || data_sp->GetByteSize() != header_size)
    return nullptr;

  if (!elf::ELFHeader::MagicBytesMatch(data_sp->GetBytes()))
    return nullptr;

  elf::ELFHeader elf_header;
  DataExtractor data(data_sp, eByteOrderLittle, 4);
  offset_t data_offset = 0;
  if (!elf_header.Parse(data, &data_offset))
    return nullptr;

  if (elf_header.e_type != llvm::ELF::ET_CORE)
    return nullptr;

  if (elf_header.e_machine != llvm::ELF::EM_CUDA)
    return nullptr;

  return std::make_shared<ProcessNVGPUCore>(target_sp, listener_sp,
                                            *crash_file);
}

ProcessNVGPUCore::ProcessNVGPUCore(TargetSP target_sp, ListenerSP listener_sp,
                                   const FileSpec &core_file)
    : PostMortemProcess(target_sp, listener_sp, core_file) {}

ProcessNVGPUCore::~ProcessNVGPUCore() = default;

bool ProcessNVGPUCore::CanDebug(TargetSP target_sp,
                                bool plugin_specified_by_name) {
  if (!m_core_module_sp && FileSystem::Instance().Exists(m_core_file)) {
    ModuleSpec core_module_spec(m_core_file, target_sp->GetArchitecture());
    // Make the core module for this process alone rather than getting it from
    // the shared module cache. The cache keys by path and checks only the
    // file's modification time, so a core regenerated at the same path with the
    // same timestamp would reuse the earlier core's state and section offsets,
    // and deleting the target would leave the core mapped in the cache.
    m_core_module_sp = std::make_shared<Module>(core_module_spec);
    ObjectFile *core_objfile = m_core_module_sp->GetObjectFile();
    if (core_objfile && core_objfile->GetType() == ObjectFile::eTypeCoreFile)
      return true;
    m_core_module_sp.reset();
  }
  return false;
}

ObjectFile *ProcessNVGPUCore::GetCoreObjectFile() const {
  if (!m_core_module_sp)
    return nullptr;
  return m_core_module_sp->GetObjectFile();
}

Status ProcessNVGPUCore::DoLoadCore() {
  Target &target = GetTarget();
  ObjectFile *core = GetCoreObjectFile();
  if (!core)
    return Status::FromErrorString("core module is not an ELF object file");

  ArchSpec arch = core->GetArchitecture();
  if (!arch.IsValid())
    return Status::FromErrorString(
        "core file has an unrecognized architecture");
  target.SetArchitecture(arch);
  target.SetIsGPUTarget(true);
  // A GPU target has no executable to be described by, and the first module
  // of a core's target is just one of its cubins. Name the session after the
  // core file, which `target list` and stop messages show instead.
  target.SetTargetSessionName(m_core_file.GetFilename().GetStringRef());

  if (PlatformSP nvgpu_platform =
          target.GetDebugger().GetPlatformList().GetOrCreate("nvgpu"))
    target.SetPlatform(nvgpu_platform);

  // Find the synthetic nvgpucore root container that ObjectFileELF built.
  SectionList *section_list = core->GetSectionList();
  if (!section_list)
    return Status::FromErrorString("core file has no section list");
  m_root_sp = section_list->FindSectionByType(eSectionTypeNVGPURoot,
                                              /*check_children=*/false);
  if (!m_root_sp)
    return Status::FromErrorString(
        "NVGPU corefile did not produce a nvgpucore root section "
        "(likely missing or malformed nvgpu-device-table)");

  LoadProducerInfo(*section_list);

  // Register the corefile module itself in the target's module list so it
  // shows up in `image list` and is reachable from the SBModule API. Without
  // this, target.modules only contains the cubin sub-modules added by
  // LoadCubinModules below, and Python tooling that walks target.modules
  // can't find the synthetic nvgpucore section tree.
  target.GetImages().AppendIfNeeded(m_core_module_sp);

  if (llvm::Error err = LoadCubinModules())
    return Status::FromError(std::move(err));

  // Advertise CUDA address spaces so the DWARF evaluator routes
  // address-space-qualified reads through DoReadMemory(ProcessAddress).
  llvm::ArrayRef<AddressSpaceInfo> address_spaces =
      nvgpu::GetAddressSpaceInfos();
  m_address_spaces.assign(address_spaces.begin(), address_spaces.end());

  // NVGPU corefiles don't carry a host process ID -- the file is GPU
  // state, not Unix process state. Use 1 to match the live NVGPU debugger.
  SetID(1);
  return Status();
}

/// Get the base name of one of a core's cubins, as live debugging names the
/// cubins it reads from the GPU.
///
/// \param[in] cubin_data
///     The cubin's bytes.
///
/// \param[in] index
///     The cubin's place among the core's cubins, which names a cubin that has
///     nothing else to be named after. Live debugging uses the cubin's module
///     handle there, which this reader does not read.
///
/// \param[in] log
///     The log to report errors reading the cubin to, or null.
///
/// \return
///     The base name, without a file extension.
static std::string GetCoreCubinBaseName(const DataBuffer &cubin_data,
                                        size_t index, Log *log) {
  llvm::Expected<llvm::object::ELF64LEObjectFile> elf =
      llvm::object::ELF64LEObjectFile::create(llvm::MemoryBufferRef(
          llvm::toStringRef(cubin_data.GetData()), /*Identifier=*/""));
  std::optional<std::string> name;
  if (elf)
    name = nvgpu::GetCubinBaseName(*elf, log);
  else
    LLDB_LOG_ERROR(log, elf.takeError(),
                   "  cannot name cubin module {1}, which does not parse: {0}",
                   index);
  return name.value_or("cuda_elf_" + std::to_string(index));
}

/// Load the sections of a core's cubin that live debugging loads, each at its
/// own address: see nvgpu::IsLoadedCubinSection. Like lldb-server, which
/// reports only sections, leave the segments unloaded.
///
/// \param[in] target
///     The target to load the sections in.
///
/// \param[in] sections
///     The cubin's sections, or those of one of its segments.
static void LoadCubinSections(Target &target, const SectionList &sections) {
  for (const SectionSP &section : sections) {
    if (section->GetType() == eSectionTypeContainer) {
      LoadCubinSections(target, section->GetChildren());
      continue;
    }
    if (nvgpu::IsLoadedCubinSection(section->Get(), section->GetFileAddress()))
      target.SetSectionLoadAddress(section, section->GetFileAddress());
  }
}

llvm::Error ProcessNVGPUCore::LoadCubinModules() {
  Log *log = GetLog(LLDBLog::Process);
  LLDB_LOG(log, "ProcessNVGPUCore::LoadCubinModules()");

  ObjectFile *core = GetCoreObjectFile();
  Target &target = GetTarget();
  ModuleList loaded_modules;
  const FileSpec &core_file = core->GetFileSpec();
  nvgpu::CubinModuleNames module_names;

  size_t cubin_count = 0;
  // Only relocated cubins become Modules. They have absolute, resolvable
  // code addresses LLDB can use for symbolication. Unrelocated (`ucubin`)
  // images are still attached to the synthetic tree for inspection via
  // `image dump sections` but aren't loaded as code Modules.
  for (const SectionSP &cubin : nvgpu_core::FindChildrenByType(
           *m_root_sp, eSectionTypeNVGPURelocatedImage)) {
    const offset_t cubin_offset = cubin->GetFileOffset();
    const offset_t cubin_size = cubin->GetFileSize();
    if (cubin_size == 0)
      continue;

    DataBufferSP cubin_data_sp = FileSystem::Instance().CreateDataBuffer(
        core_file.GetPath(), cubin_size, cubin_offset);
    if (!cubin_data_sp) {
      LLDB_LOG(log,
               "  failed to map cubin module {0} ({1}) at offset {2:x} "
               "({3} bytes); core file may be truncated",
               cubin_count, cubin->GetName(), cubin_offset, cubin_size);
      ++cubin_count;
      continue;
    }

    // Make the module from the cubin's bytes, named as live debugging names
    // the cubins it reads from the GPU. Like those, it is an image held in
    // memory rather than a file: a module named after the core file would
    // claim that file for it, and show every cubin by the same path.
    ModuleSpec module_spec(
        FileSpec(module_names.GetUniqueName(
            GetCoreCubinBaseName(*cubin_data_sp, cubin_count, log))),
        UUID(), cubin_data_sp);

    // Make the cubin's module for this target alone, as live debugging does
    // for the cubins it reads from the GPU, rather than get it from the shared
    // module cache. The cache would match it by name alone and never sees it
    // change, so a later core with a cubin of the same name, such as this core
    // regenerated, would get this core's cubin. A core lists each cubin once,
    // so unlike the live path, this need not look for the module in the
    // target's images first.
    auto module_sp = std::make_shared<Module>(module_spec);
    if (!module_sp->GetObjectFile()) {
      LLDB_LOG(log,
               "  failed to load cubin module {0} ({1}) at offset {2:x} "
               "({3} bytes); core file may be truncated",
               cubin_count, cubin->GetName(), cubin_offset, cubin_size);
      ++cubin_count;
      continue;
    }

    // Don't notify per cubin: the ModulesDidLoad call after this loop
    // announces every cubin added here at once, after all their load addresses
    // are set. Notifying here would also announce each cubin before its load
    // address is set, and each notification rescans every module loaded so far.
    target.GetImages().Append(module_sp, /*notify=*/false);

    if (SectionList *sections = module_sp->GetSectionList())
      LoadCubinSections(target, *sections);
    // Collect every cubin added above, even one with no loadable sections:
    // the ModulesDidLoad call after this loop is its only announcement.
    loaded_modules.Append(module_sp);

    LLDB_LOG(log,
             "  loaded cubin module {0} ({1}) at offset {2:x} ({3} bytes) as "
             "{4}",
             cubin_count, cubin->GetName(), cubin_offset, cubin_size,
             module_sp->GetFileSpec().GetFilename());
    ++cubin_count;
  }

  target.ModulesDidLoad(loaded_modules);
  return llvm::Error::success();
}

std::optional<DataExtractor>
ProcessNVGPUCore::GetNVGPUMetadata(const SectionList &sections) {
  // The metadata leaf hangs under the nvgpucore root, so search recursively.
  SectionSP sect_sp = sections.FindSectionByType(eSectionTypeNVGPUMetadata,
                                                 /*check_children=*/true);
  if (!sect_sp)
    return std::nullopt;
  DataExtractor data;
  if (sect_sp->GetSectionData(data))
    return data;
  return std::nullopt;
}

void ProcessNVGPUCore::LoadProducerInfo(const SectionList &sections) {
  Log *log = GetLog(LLDBLog::Process);

  if (std::optional<DataExtractor> metadata = GetNVGPUMetadata(sections))
    m_producer = nvgpu_core::DecodeProducerInfo(*metadata);

  if (!m_producer) {
    // The metadata section was added in driver r565, so every supported
    // in-major coredump has it. A missing section means we can't confirm the
    // producing driver matches this build; reads stay in-bounds (absent
    // fields read back as zero via the per-entry-size zero-fill in Decode),
    // but surface a warning since GPU state may be missing or misdecoded.
    Debugger::ReportWarning(
        "NVGPU corefile has no metadata section; the producing driver version "
        "could not be determined and some GPU state may be missing or decoded "
        "incorrectly.",
        GetTarget().GetDebugger().GetID());
    return;
  }

  LLDB_LOG(log, "NVGPU corefile producer: GPU driver branch r{0}, CUDA {1}.{2}",
           m_producer->driver_branch, m_producer->cuda_major,
           m_producer->cuda_minor);

  // Single-major policy: a coredump from a different CUDA major release may
  // use an incompatible field layout. Don't fail the load (the per-entry-size
  // zero-fill still keeps reads in-bounds), but surface a warning to the user
  // -- not just the log channel -- since GPU state may be decoded incorrectly.
  if (m_producer->cuda_major != 0 &&
      m_producer->cuda_major != CUDBG_API_VERSION_MAJOR)
    Debugger::ReportWarning(
        llvm::formatv(
            "NVGPU corefile was produced by CUDA {0}.{1}, but this debugger "
            "was built for CUDA {2}.x. Cross-major-release coredumps are not "
            "supported; some GPU state may be missing or decoded incorrectly.",
            m_producer->cuda_major, m_producer->cuda_minor,
            CUDBG_API_VERSION_MAJOR)
            .str(),
        GetTarget().GetDebugger().GetID());
}

bool ProcessNVGPUCore::DoUpdateThreadList(ThreadList &old_thread_list,
                                          ThreadList &new_thread_list) {
  Log *log = GetLog(LLDBLog::Process);

  ObjectFile *core = GetCoreObjectFile();

  uint32_t tid = 0;
  uint32_t sm_exception_threads = 0;

  // Walking SMs (rather than warps directly) lets each SM's lanes be checked
  // for an exception, so a fault recorded only at SM level that no lane carries
  // can still be surfaced below. Warps are descendants of SMs, so the resulting
  // thread order is unchanged.
  for (const SectionSP &sm :
       nvgpu_core::FindDescendantsByType(*m_root_sp, eSectionTypeNVGPUSm)) {
    // Whether a lane on this SM carries an exception, its own or the SM's.
    bool sm_has_lane_exception = false;

    for (const SectionSP &warp :
         nvgpu_core::FindDescendantsByType(*sm, eSectionTypeNVGPUWarp)) {
      llvm::Expected<nvgpu_core::WarpEntry> warp_or =
          nvgpu_core::ReadAndDecode<nvgpu_core::WarpEntry>(warp, core);
      if (!warp_or) {
        LLDB_LOG_ERROR(log, warp_or.takeError(),
                       "ProcessNVGPUCore: skipping warp at {1}: {0}",
                       warp->GetName());
        continue;
      }

      for (const SectionSP &lane :
           nvgpu_core::FindChildrenByType(*warp, eSectionTypeNVGPULane)) {
        llvm::Expected<nvgpu_core::LaneEntry> lane_or =
            nvgpu_core::ReadAndDecode<nvgpu_core::LaneEntry>(lane, core);
        if (!lane_or) {
          LLDB_LOG_ERROR(log, lane_or.takeError(),
                         "ProcessNVGPUCore: skipping lane at {1}: {0}",
                         lane->GetName());
          continue;
        }

        // Section IDs encode table rows, not hardware lane IDs. Producers
        // can compact the table (e.g. hardware lane 29 in row 0); masks and
        // stop attribution must use the lane ID stored in the row instead.
        const uint32_t lane_idx = lane_or->ln;
        if (lane_idx >= 32 || !warp_or->IsLaneValid(lane_idx))
          continue;
        ++tid;
        auto thread_sp =
            std::make_shared<ThreadNVGPUCore>(*this, tid, lane, lane_idx);
        new_thread_list.AddThread(thread_sp);

        const bool has_exception = thread_sp->GetAttributedException() != 0;
        sm_has_lane_exception |= has_exception;
        // Remember the first thread of each stop kind so an interesting
        // thread is auto-selected: prefer an exception, fall back to a trap.
        if (m_exception_tid == LLDB_INVALID_THREAD_ID && has_exception) {
          m_exception_tid = tid;
        } else if (m_stop_tid == LLDB_INVALID_THREAD_ID &&
                   thread_sp->IsAtTrap()) {
          m_stop_tid = tid;
        }
      }
    }

    // A lane carrying any exception, its own or the SM's, is taken to account
    // for its SM's fault, even if that exception or error PC differs from the
    // SM row's: a lane's own exception can also be recorded in its SM row, and
    // a stand-in would then show the same fault twice.
    if (sm_has_lane_exception)
      continue;

    // No lane on this SM carries an exception. If the SM row nonetheless
    // records a fault, no lane claimed it and it would otherwise be invisible,
    // so stand in for it with a thread carrying the SM's error PC as its only
    // frame. This happens when no lane survived to the dump (a kernel that
    // faulted but ran to completion before the coredump was written), and
    // when no surviving lane may claim an exception: ThreadNVGPUCore gives one
    // only to an active lane, the exception in its own row or, on a warp with
    // a valid error PC, its SM's.
    llvm::Expected<nvgpu_core::SMEntry> sm_or =
        nvgpu_core::ReadAndDecode<nvgpu_core::SMEntry>(sm, core);
    if (!sm_or) {
      LLDB_LOG_ERROR(log, sm_or.takeError(),
                     "ProcessNVGPUCore: cannot check SM at {1} for an "
                     "exception no lane carries: {0}",
                     sm->GetName());
      continue;
    }
    if (sm_or->exception == 0)
      continue;

    ++tid;
    new_thread_list.AddThread(
        std::make_shared<ThreadNVGPUCore>(*this, tid, sm, *sm_or));
    ++sm_exception_threads;
    if (m_sm_exception_tid == LLDB_INVALID_THREAD_ID)
      m_sm_exception_tid = tid;
  }

  LLDB_LOG(log,
           "ProcessNVGPUCore: created {0} threads ({1} standing in for "
           "SM-level exceptions no lane carries)",
           tid, sm_exception_threads);
  return tid > 0;
}

size_t ProcessNVGPUCore::ReadMemory(const ProcessAddress &process_addr,
                                    void *buf, size_t size, Status &error) {
  error.Clear();
  if (!process_addr.IsInDefaultAddressSpace())
    return DoReadMemory(process_addr, buf, size, error);

  addr_t addr = process_addr.GetValue();
  if (ABISP abi_sp = GetABI())
    addr = abi_sp->FixAnyAddress(addr);
  return ReadGlobalMemory(addr, buf, size, error);
}

SectionSP ProcessNVGPUCore::FindGlobalMemorySection(addr_t addr) const {
  for (SectionType t :
       {eSectionTypeNVGPUGlobalMemory, eSectionTypeNVGPUManagedMemory})
    for (const SectionSP &mem : nvgpu_core::FindChildrenByType(*m_root_sp, t))
      if (mem->ContainsFileAddress(addr))
        return mem;
  return nullptr;
}

size_t ProcessNVGPUCore::ReadGlobalMemory(addr_t addr, void *buf, size_t size,
                                          Status &error) {
  ObjectFile *core_objfile = GetCoreObjectFile();

  SectionSP region = FindGlobalMemorySection(addr);
  if (!region) {
    error = Status::FromErrorStringWithFormat(
        "core file does not contain 0x%" PRIx64, addr);
    return 0;
  }

  const offset_t offset = addr - region->GetFileAddress();
  const size_t bytes_to_read =
      std::min(static_cast<offset_t>(size), region->GetByteSize() - offset);
  if (bytes_to_read == 0)
    return 0;
  return core_objfile->CopyData(region->GetFileOffset() + offset, bytes_to_read,
                                buf);
}

/// Read `size` bytes from `addr` within `mem_section`'s data window. Returns
/// 0 if the section is null/empty or `addr` is outside its file-address
/// range.
static size_t ReadFromMemorySection(SectionSP mem_section, addr_t addr,
                                    void *buf, size_t size, ObjectFile *core) {
  if (!mem_section || !mem_section->ContainsFileAddress(addr))
    return 0;
  DataExtractor data;
  core->ReadSectionData(mem_section.get(), data);
  if (data.GetByteSize() == 0)
    return 0;
  const offset_t offset = addr - mem_section->GetFileAddress();
  const size_t bytes_to_read =
      std::min<offset_t>(size, data.GetByteSize() - offset);
  return data.CopyData(offset, bytes_to_read, buf);
}

/// Read `size` bytes at `offset` from a section's raw payload. Unlike
/// `ReadFromMemorySection`, this does not use the section's file address and
/// therefore also works for metadata-only leaves such as parameter memory.
static size_t ReadFromSectionData(SectionSP section, offset_t offset, void *buf,
                                  size_t size, ObjectFile *core) {
  if (!section)
    return 0;
  DataExtractor data;
  core->ReadSectionData(section.get(), data);
  if (offset >= data.GetByteSize())
    return 0;
  const size_t bytes_to_read =
      std::min<offset_t>(size, data.GetByteSize() - offset);
  return data.CopyData(offset, bytes_to_read, buf);
}

/// Test whether `addr` falls within one of the grid's constant banks. Each
/// constbank table row is its own `eSectionTypeNVGPUConstBank` leaf (fanned
/// out by `ObjectFileELF::BuildNVGPUSectionList`), so the row stride is the
/// producer's sh_entsize rather than a hardcoded size.
static bool AddressInGridConstBanks(const Section &grid, ObjectFile *core,
                                    addr_t addr) {
  Log *log = GetLog(LLDBLog::Process);
  for (const SectionSP &cb :
       nvgpu_core::FindChildrenByType(grid, eSectionTypeNVGPUConstBank)) {
    llvm::Expected<nvgpu_core::ConstBankEntry> entry_or =
        nvgpu_core::ReadAndDecode<nvgpu_core::ConstBankEntry>(cb, core);
    if (!entry_or) {
      LLDB_LOG_ERROR(log, entry_or.takeError(),
                     "constbank scan: failed to decode row: {0}");
      continue;
    }
    if (entry_or->Contains(addr))
      return true;
  }
  return false;
}

static std::optional<nvgpu_core::ContextEntry>
FindContextEntry(const Section &device, uint64_t context_id, ObjectFile *core) {
  Log *log = GetLog(LLDBLog::Process);
  for (const SectionSP &context_sp :
       nvgpu_core::FindChildrenByType(device, eSectionTypeNVGPUContext)) {
    llvm::Expected<nvgpu_core::ContextEntry> context_or =
        nvgpu_core::ReadAndDecode<nvgpu_core::ContextEntry>(context_sp, core);
    if (!context_or) {
      LLDB_LOG_ERROR(log, context_or.takeError(),
                     "context lookup: failed to decode context row: {0}");
      continue;
    }
    if (context_or->contextId == context_id)
      return *context_or;
  }
  return std::nullopt;
}

static size_t FailAddressSpaceRead(const AddressSpaceInfo &info, addr_t addr,
                                   Status &error) {
  error = Status::FromErrorStringWithFormat(
      "core file does not contain address space '%s' address 0x%" PRIx64,
      info.name.c_str(), addr);
  return 0;
}

static bool IsAddressInGenericWindow(addr_t addr, addr_t window_base) {
  // TODO: Pre-Hopper and SM90 32-bit/32on64 compatibility mode use a 16 MiB
  // shared window. Normal SM90+ mode uses a 4 GiB shared window with 16 MiB
  // DSMEM rank strides. Version-1 cores record only the window bases, not the
  // active mode or window sizes, so keep the legacy size until that ambiguity
  // can be resolved. The local window remains 16 MiB.
  constexpr addr_t kGenericMemoryWindowSize = 16 * 1024 * 1024;
  return addr >= window_base && addr - window_base < kGenericMemoryWindowSize;
}

size_t ProcessNVGPUCore::DoReadMemory(const ProcessAddress &process_addr,
                                      void *buf, size_t size, Status &error) {
  Log *log = GetLog(LLDBLog::Process);
  const addr_t addr = process_addr.GetValue();

  if (process_addr.IsInDefaultAddressSpace())
    return ReadGlobalMemory(addr, buf, size, error);

  llvm::Expected<AddressSpaceInfo> info_or =
      GetAddressSpaceInfo(process_addr.GetAddressSpace());
  if (!info_or) {
    error = Status::FromError(info_or.takeError());
    return 0;
  }
  const AddressSpaceInfo &info = *info_or;

  LLDB_LOG(log,
           "ProcessNVGPUCore::DoReadMemory(ProcessAddress) addr={0:x} "
           "space={1} size={2}",
           addr, info.name, size);

  // Global memory is not thread-specific and requires no hierarchy lookup.
  if (info.space_id == nvgpu::GlobalStorage)
    return ReadGlobalMemory(addr, buf, size, error);

  ObjectFile *core = GetCoreObjectFile();

  // Honor an explicitly qualified thread. Existing core-file callers often
  // omit one, so retain their selected-thread fallback.
  ThreadSP thread_sp;
  if (std::optional<lldb::tid_t> tid = process_addr.GetThreadID()) {
    thread_sp = GetThreadList().FindThreadByID(*tid);
    if (!thread_sp) {
      error = Status::FromErrorStringWithFormat("invalid thread ID 0x%" PRIx64,
                                                *tid);
      return 0;
    }
  } else {
    thread_sp = GetThreadList().GetSelectedThread();
  }
  if (!thread_sp) {
    error = Status::FromErrorString("no thread for address space read");
    return 0;
  }

  auto *gpu_thread = static_cast<ThreadNVGPUCore *>(thread_sp.get());

  SectionSP lane_sp = gpu_thread->GetLaneSection();
  SectionSP cta_sp = gpu_thread->GetCTASection();
  SectionSP dev_sp = gpu_thread->GetDeviceSection();

  auto read_child = [&](SectionSP parent, SectionType type,
                        addr_t section_addr) -> size_t {
    if (parent) {
      SectionSP child = nvgpu_core::FindChildByType(*parent, type);
      size_t bytes =
          ReadFromMemorySection(child, section_addr, buf, size, core);
      if (bytes != 0)
        return bytes;
    }
    return FailAddressSpaceRead(info, addr, error);
  };

  switch (info.space_id) {
  case nvgpu::SharedStorage:
    return read_child(cta_sp, eSectionTypeNVGPUSharedMemory, addr);
  case nvgpu::LocalStorage:
    return read_child(lane_sp, eSectionTypeNVGPULocalMemory, addr);
  case nvgpu::ConstStorage:
  case nvgpu::ParamStorage:
  case nvgpu::GenericStorage:
    break;
  case nvgpu::GlobalStorage:
    llvm_unreachable("global address space handled before thread lookup");
  default:
    error = Status::FromErrorStringWithFormat(
        "unsupported CUDA address space '%s'", info.name.c_str());
    return 0;
  }

  llvm::Expected<nvgpu_core::CTAEntry> cta_or =
      nvgpu_core::ReadAndDecode<nvgpu_core::CTAEntry>(cta_sp, core);
  if (!cta_or) {
    LLDB_LOG_ERROR(log, cta_or.takeError(),
                   "address-space grid lookup: failed to decode CTA row: {0}");
    return FailAddressSpaceRead(info, addr, error);
  }

  llvm::Expected<nvgpu_core::GridLookupResult> grid_or =
      nvgpu_core::FindGridByID(dev_sp, cta_or->gridId64, core);
  if (!grid_or) {
    LLDB_LOG_ERROR(log, grid_or.takeError(),
                   "address-space grid lookup failed: {0}");
    return FailAddressSpaceRead(info, addr, error);
  }

  const nvgpu_core::GridLookupResult &grid = *grid_or;

  switch (info.space_id) {
  case nvgpu::ConstStorage: {
    if (!AddressInGridConstBanks(*grid.section_sp, core, addr)) {
      error = Status::FromErrorStringWithFormat(
          "address 0x%" PRIx64 " is not within any constant bank", addr);
      return 0;
    }
    size_t bytes = ReadGlobalMemory(addr, buf, size, error);
    if (bytes != 0)
      return bytes;
    return FailAddressSpaceRead(info, addr, error);
  }

  case nvgpu::ParamStorage: {
    if (addr < grid.entry.paramsOffset)
      return FailAddressSpaceRead(info, addr, error);
    SectionSP param_sp = nvgpu_core::FindChildByType(
        *grid.section_sp, eSectionTypeNVGPUParamMemory);
    size_t bytes = ReadFromSectionData(param_sp, addr - grid.entry.paramsOffset,
                                       buf, size, core);
    if (bytes != 0)
      return bytes;
    return FailAddressSpaceRead(info, addr, error);
  }

  case nvgpu::GenericStorage: {
    // A generic address belongs to this grid's CUDA context. Shared and local
    // addresses occupy fixed 16 MiB windows; every other generic address
    // keeps its value and is read as global memory.
    if (!dev_sp)
      return FailAddressSpaceRead(info, addr, error);
    std::optional<nvgpu_core::ContextEntry> context =
        FindContextEntry(*dev_sp, grid.entry.contextId, core);
    if (!context)
      return FailAddressSpaceRead(info, addr, error);

    // TODO: When the shared window above is extended for normal SM90+ mode,
    // decode the 16 MiB DSMEM rank stride and read the matching CTA instead
    // of always using the selected thread's CTA.
    if (IsAddressInGenericWindow(addr, context->sharedWindowBase))
      return read_child(cta_sp, eSectionTypeNVGPUSharedMemory,
                        addr - context->sharedWindowBase);

    if (IsAddressInGenericWindow(addr, context->localWindowBase))
      return read_child(lane_sp, eSectionTypeNVGPULocalMemory,
                        addr - context->localWindowBase);

    size_t bytes = ReadGlobalMemory(addr, buf, size, error);
    return bytes != 0 ? bytes : FailAddressSpaceRead(info, addr, error);
  }

  case nvgpu::GlobalStorage:
  case nvgpu::LocalStorage:
  case nvgpu::SharedStorage:
  default:
    llvm_unreachable("address space handled before grid lookup");
  }
}

Status ProcessNVGPUCore::DoGetMemoryRegionInfo(addr_t load_addr,
                                               MemoryRegionInfo &region_info) {
  region_info.Clear();

  SectionSP region = FindGlobalMemorySection(load_addr);
  if (region) {
    region_info.GetRange().SetRangeBase(region->GetFileAddress());
    region_info.GetRange().SetByteSize(region->GetByteSize());
    region_info.SetReadable(MemoryRegionInfo::eYes);
    region_info.SetWritable(MemoryRegionInfo::eNo);
    region_info.SetExecutable(MemoryRegionInfo::eNo);
    region_info.SetMapped(MemoryRegionInfo::eYes);
    return Status();
  }

  region_info.GetRange().SetRangeBase(load_addr);
  region_info.GetRange().SetByteSize(0);
  region_info.SetReadable(MemoryRegionInfo::eNo);
  region_info.SetWritable(MemoryRegionInfo::eNo);
  region_info.SetExecutable(MemoryRegionInfo::eNo);
  region_info.SetMapped(MemoryRegionInfo::eNo);
  return Status();
}
