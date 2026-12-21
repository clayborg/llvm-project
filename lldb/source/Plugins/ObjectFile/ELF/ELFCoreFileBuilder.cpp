//===-- ELFCoreFileBuilder.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ELFCoreFileBuilder.h"

#include "Plugins/Process/Utility/ELFLinuxCoreNotes.h"

#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/Progress.h"
#include "lldb/Core/Section.h"
#include "lldb/Target/MemoryRegionInfo.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/StopInfo.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Target/UnixSignals.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/ProcessInfo.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <memory>
#include <type_traits>

using namespace lldb;
using namespace lldb_private;
using namespace llvm::ELF;

// The largest amount of memory that is read from the process in one go.
static constexpr uint64_t g_max_chunk_size = 16 * 1024 * 1024;

/// View a serialized ELF structure as bytes.
template <typename T> static llvm::StringRef GetBytes(const T &value) {
  static_assert(std::is_trivially_copyable_v<T>);
  return llvm::StringRef(reinterpret_cast<const char *>(&value), sizeof(T));
}

// The size of the Linux siginfo_t, which is the contents of NT_SIGINFO.
static constexpr size_t g_siginfo_size = 128;

void ELFCoreFileBuilder::AddNote(llvm::StringRef owner, uint32_t type,
                                 llvm::StringRef desc) {
  // Linux core notes are 4-byte aligned, including in ELF64 files.
  constexpr size_t note_align = 4;
  ELFT::Nhdr nhdr;
  // The size of the name includes the null terminator.
  nhdr.n_namesz = owner.size() + 1;
  nhdr.n_descsz = desc.size();
  nhdr.n_type = type;

  const size_t end = m_notes.size() + nhdr.getSize(note_align);
  m_notes += GetBytes(nhdr);
  m_notes += owner;
  m_notes.resize(llvm::alignTo(m_notes.size() + 1, note_align));
  m_notes += desc;
  m_notes.resize(end);
}

// Linux core readers treat the first thread as the one that caused the stop.
// Prefer the selected thread if several threads have stop reasons.
static void SelectFirstThread(std::vector<ThreadSP> &threads,
                              const ThreadSP &selected) {
  auto first = llvm::find(threads, selected);
  if (first != threads.end())
    std::rotate(threads.begin(), first, first + 1);
  auto stopped = llvm::find_if(threads, [](const ThreadSP &thread) {
    return thread->ThreadStoppedForAReason();
  });
  if (stopped != threads.end())
    std::rotate(threads.begin(), stopped, stopped + 1);
}

MemoryRegionInfos ELFCoreFileBuilder::GetMappedFiles() {
  MemoryRegionInfos files;
  Target &target = m_process_sp->GetTarget();
  for (const MemoryRegionInfo &region : m_regions) {
    llvm::StringRef name = region.GetName().GetStringRef();
    if (name.empty())
      continue;
    if (region.GetFileOffset()) {
      files.push_back(region);
      continue;
    }

    if (name.starts_with("["))
      continue;
    // Older remote stubs omit file offsets. Try the loaded sections.
    ModuleSP module_sp =
        target.GetImages().FindFirstModule(ModuleSpec(FileSpec(name)));
    SectionList *sections = module_sp ? module_sp->GetSectionList() : nullptr;
    if (!sections)
      continue;

    const lldb::addr_t region_start = region.GetRange().GetRangeBase();
    const lldb::addr_t region_end = region.GetRange().GetRangeEnd();
    for (const SectionSP &section_sp : *sections) {
      const lldb::addr_t load_addr = section_sp->GetLoadBaseAddress(&target);
      if (load_addr == LLDB_INVALID_ADDRESS || section_sp->GetFileSize() == 0)
        continue;
      if (load_addr >= region_end ||
          load_addr + section_sp->GetByteSize() <= region_start)
        continue;
      // The region starts on a page boundary, which can be before the address
      // the section was loaded at.
      const uint64_t file_offset =
          section_sp->GetFileOffset() + region_start - load_addr;
      if (file_offset >
              section_sp->GetFileOffset() + section_sp->GetFileSize() ||
          file_offset % m_page_size != 0)
        continue;
      files.push_back(region);
      files.back().SetFileOffset(file_offset);
      break;
    }
  }
  return files;
}

void ELFCoreFileBuilder::AddMappedFiles() {
  const MemoryRegionInfos files = GetMappedFiles();
  if (files.empty())
    return;

  // NT_FILE stores all mapping triples before the NUL-terminated paths.
  std::string desc;
  llvm::raw_string_ostream os(desc);
  llvm::support::endian::Writer writer(os, ELFT::Endianness);
  writer.write<uint64_t>(files.size());
  // A core from another writer may use byte offsets for unaligned mappings.
  const uint64_t unit =
      llvm::all_of(files,
                   [&](const auto &file) {
                     return *file.GetFileOffset() % m_page_size == 0;
                   })
          ? m_page_size
          : 1;
  writer.write(unit);
  for (const MemoryRegionInfo &file : files) {
    writer.write(file.GetRange().GetRangeBase());
    writer.write(file.GetRange().GetRangeEnd());
    writer.write(*file.GetFileOffset() / unit);
  }
  for (const MemoryRegionInfo &file : files)
    os << file.GetName().GetStringRef() << '\0';
  AddNote("CORE", NT_FILE, desc);
}

// Represent debugger stops such as breakpoints as SIGTRAP.
static int GetStopSignal(Thread &thread, int sigtrap) {
  StopInfoSP stop = thread.GetStopInfo();
  if (!stop || !stop->IsValid())
    return 0;
  switch (stop->GetStopReason()) {
  case eStopReasonInvalid:
  case eStopReasonNone:
    return 0;
  case eStopReasonSignal:
  case eStopReasonInterrupt:
    return stop->GetValue();
  default:
    return sigtrap;
  }
}

void ELFCoreFileBuilder::AddSiginfo(Thread &thread, int signo) {
  auto bytes = thread.GetSiginfo(g_siginfo_size);
  if (!bytes) {
    llvm::consumeError(bytes.takeError());
    return;
  }
  // A remote stub may report stale siginfo for a different signal.
  llvm::StringRef data = (*bytes)->getBuffer();
  if (data.size() == g_siginfo_size &&
      llvm::support::endian::read32le(data.data()) ==
          static_cast<uint32_t>(signo))
    AddNote("CORE", NT_SIGINFO, data);
}

Status ELFCoreFileBuilder::AddNotes() {
  auto threads = m_process_sp->CalculateCoreFileThreadList(m_save_core_options);
  if (threads.empty())
    return Status::FromErrorString("no threads to save");

  SelectFirstThread(threads, m_process_sp->GetThreadList().GetSelectedThread());

  // Use the same process snapshot for every thread.
  ProcessInstanceInfo info;
  if (!m_process_sp->GetProcessInfo(info)) {
    info.Clear();
    info.SetProcessID(m_process_sp->GetID());
    if (ModuleSP exe = m_process_sp->GetTarget().GetExecutableModule())
      info.SetExecutableFile(exe->GetFileSpec(), false);
  }

  const int sigtrap =
      m_process_sp->GetUnixSignals()->GetSignalNumberFromName("SIGTRAP");
  for (const ThreadSP &thread : threads) {
    const int signo = GetStopSignal(*thread, sigtrap);
    auto notes = m_arch.read_thread_notes(*thread, info, signo);
    if (!notes)
      return Status::FromError(notes.takeError());
    AddNote("CORE", NT_PRSTATUS, notes->prstatus);
    // Linux interleaves the process-wide notes with the first thread.
    if (thread == threads.front()) {
      auto psinfo = ELFLinuxPrPsInfo::Populate(info, m_process_sp->GetState());
      if (!psinfo)
        return Status::FromErrorString("unable to create NT_PRPSINFO");
      AddNote("CORE", NT_PRPSINFO, GetBytes(*psinfo));
    }
    if (signo)
      AddSiginfo(*thread, signo);
    if (thread == threads.front()) {
      DataExtractor auxv = m_process_sp->GetAuxvData();
      if (auxv.GetByteSize())
        AddNote("CORE", NT_AUXV, llvm::toStringRef(auxv.GetData()));
      AddMappedFiles();
    }

    for (const auto &reg : notes->registers)
      AddNote(reg.owner, reg.type, reg.data);
  }
  return Status();
}

void ELFCoreFileBuilder::AddMemoryList() {
  ELFT::Phdr &notes = m_program_headers.emplace_back();
  notes.p_type = PT_NOTE;
  notes.p_filesz = m_notes.size();
  notes.p_align = 4;

  // Preserve every mapping, including the part of each stack below SP.
  for (const MemoryRegionInfo &region : m_regions) {
    ELFT::Phdr &load = m_program_headers.emplace_back();
    load.p_type = PT_LOAD;
    load.p_flags =
        (region.GetReadable() == MemoryRegionInfo::eYes ? PF_R : 0) |
        (region.GetWritable() == MemoryRegionInfo::eYes ? PF_W : 0) |
        (region.GetExecutable() == MemoryRegionInfo::eYes ? PF_X : 0);
    load.p_vaddr = region.GetRange().GetRangeBase();
    load.p_memsz = region.GetRange().GetByteSize();
    load.p_filesz = load.p_memsz;
    load.p_align = m_page_size;
  }
}

void ELFCoreFileBuilder::WriteMemory(llvm::raw_fd_ostream &os,
                                     const ELFT::Phdr &segment,
                                     DataBufferHeap &buffer) {
  // Leave inaccessible reservations sparse. Probing them via ptrace can
  // fault in large parts of the inferior's unused address space.
  if (!(segment.p_flags & PF_R))
    return;

  Log *log = GetLog(LLDBLog::Object);
  const lldb::addr_t end = segment.p_vaddr + segment.p_filesz;
  lldb::addr_t addr = segment.p_vaddr;
  while (addr < end && !os.has_error()) {
    // Batch consecutive pages for remote targets. If the stub rejects the
    // whole request, retry just the current page before leaving a hole.
    const size_t page = std::min(end - addr, m_page_size - addr % m_page_size);
    const size_t size = std::min<uint64_t>(end - addr, buffer.GetByteSize());
    Status error;
    size_t n = m_process_sp->ReadMemoryFromInferior(addr, buffer.GetBytes(),
                                                    size, error);
    if (!n && size > page)
      n = m_process_sp->ReadMemoryFromInferior(addr, buffer.GetBytes(), page,
                                               error);
    if (!n) {
      LLDB_LOG(log, "zero-filling unreadable memory [{0:x}-{1:x}): {2}", addr,
               addr + page, error);
      addr += page;
      continue;
    }
    const uint64_t offset = segment.p_offset + (addr - segment.p_vaddr);
    if (os.tell() != offset)
      os.seek(offset);
    os.write(reinterpret_cast<const char *>(buffer.GetBytes()), n);
    addr += n;
  }
}

llvm::Error ELFCoreFileBuilder::WriteCore(int fd) {
  const uint64_t count = m_program_headers.size();
  const uint64_t notes_offset = sizeof(ELFT::Ehdr) + count * sizeof(ELFT::Phdr);
  m_program_headers.front().p_offset = notes_offset;
  uint64_t offset = notes_offset + m_notes.size();

  ELFT::Ehdr ehdr = {};
  std::copy_n(ElfMagic, sizeof(ElfMagic) - 1, ehdr.e_ident);
  ehdr.e_ident[EI_CLASS] = ELFCLASS64;
  ehdr.e_ident[EI_DATA] = ELFDATA2LSB;
  ehdr.e_ident[EI_VERSION] = EV_CURRENT;
  // A re-saved core may have no LINUX notes to identify the OS.
  ehdr.e_ident[EI_OSABI] = ELFOSABI_GNU;
  ehdr.e_type = ET_CORE;
  ehdr.e_machine = m_arch.machine;
  ehdr.e_version = EV_CURRENT;
  ehdr.e_phoff = sizeof(ELFT::Ehdr);
  ehdr.e_ehsize = sizeof(ELFT::Ehdr);
  ehdr.e_phentsize = sizeof(ELFT::Phdr);
  ehdr.e_phnum = static_cast<uint16_t>(count);

  // If the number of program headers doesn't fit in e_phnum, then it is stored
  // in the sh_info field of the first section header.
  ELFT::Shdr shdr = {};
  if (count >= PN_XNUM) {
    ehdr.e_phnum = PN_XNUM;
    ehdr.e_shoff = llvm::alignTo(offset, 8);
    offset = ehdr.e_shoff + sizeof(shdr);
    ehdr.e_shentsize = sizeof(ELFT::Shdr);
    ehdr.e_shnum = 1;
    ehdr.e_shstrndx = SHN_UNDEF;
    shdr.sh_type = SHT_NULL;
    shdr.sh_size = 1;
    shdr.sh_link = SHN_UNDEF;
    shdr.sh_info = static_cast<uint32_t>(count);
  }

  auto loads = llvm::drop_begin(m_program_headers);
  uint64_t buffer_size = 0;
  for (auto &load : loads) {
    // p_offset and p_vaddr must be congruent modulo p_align.
    offset += (load.p_vaddr - offset) % m_page_size;
    if (offset > INT64_MAX || load.p_filesz > INT64_MAX - offset)
      return llvm::createStringError("ELF core file is too large");
    load.p_offset = offset;
    offset += load.p_filesz;
    buffer_size = std::max<uint64_t>(buffer_size, load.p_filesz);
  }

  // Size the new file once. Unwritten bytes, including trailing unreadable
  // pages in the last mapping, read back as zeros without consuming blocks.
  if (std::error_code ec = llvm::sys::fs::resize_file_sparse(fd, offset))
    return llvm::errorCodeToError(ec);
  llvm::raw_fd_ostream os(fd, /*shouldClose=*/false);
  os.seek(0);
  os << GetBytes(ehdr);
  for (const auto &header : m_program_headers)
    os << GetBytes(header);
  os << m_notes;
  if (ehdr.e_shoff) {
    os.seek(ehdr.e_shoff);
    os << GetBytes(shdr);
  }

  DataBufferHeap buffer(std::min(buffer_size, g_max_chunk_size), 0);
  Progress progress("Saving ELF core file", "", count - 1);
  for (const auto &load : loads) {
    progress.Increment();
    WriteMemory(os, load, buffer);
    if (os.has_error())
      break;
  }
  os.flush();
  auto ec = os.error();
  os.clear_error();
  return llvm::errorCodeToError(ec);
}

llvm::Error ELFCoreFileBuilder::WriteFile(int fd) {
  if (Status err = m_process_sp->GetMemoryRegions(m_regions); err.Fail())
    return err.takeError();
  llvm::erase_if(m_regions, [](const MemoryRegionInfo &region) {
    return region.GetMapped() != MemoryRegionInfo::eYes ||
           !region.GetRange().IsValid();
  });
  if (m_regions.empty())
    return llvm::createStringError("no memory regions to save");

  // Prefer the target's VM page size when the process reports it.
  for (const MemoryRegionInfo &region : m_regions) {
    if (region.GetPageSize() > 0 && llvm::isPowerOf2_64(region.GetPageSize())) {
      m_page_size = region.GetPageSize();
      break;
    }
  }
  if (Status err = AddNotes(); err.Fail())
    return err.takeError();
  AddMemoryList();
  return WriteCore(fd);
}

Status ELFCoreFileBuilder::Save() {
  // Only replace the destination once the entire dump has been written.
  const std::string path = m_save_core_options.GetOutputFile()->GetPath();
  using namespace llvm::sys::fs;
  auto file = TempFile::create(path + "-%%%%%%", owner_read | owner_write);
  if (!file)
    return Status::FromError(file.takeError());
  if (llvm::Error err = WriteFile(file->FD))
    return Status::FromError(llvm::joinErrors(std::move(err), file->discard()));
  return Status::FromError(file->keep(path));
}
