//===-- ELFCoreFileBuilder.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ELFCoreFileBuilder.h"
#include "ELFHeader.h"

#include "Plugins/Process/Utility/AuxVector.h"
#include "Plugins/Process/Utility/ELFLinkMap.h"
#include "Plugins/Process/Utility/ELFLinuxCoreNotes.h"
#include "Plugins/Process/Utility/LinuxProcMaps.h"
#include "Plugins/Process/Utility/RegisterContextLinux_x86_64.h"
#include "Plugins/Process/Utility/RegisterContext_x86.h"
#include "Plugins/Process/Utility/lldb-x86-register-enums.h"

#include "lldb/Core/Address.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/Progress.h"
#include "lldb/Core/Section.h"
#include "lldb/Host/File.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Target/MemoryRegionInfo.h"
#include "lldb/Target/Platform.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/RegisterContext.h"
#include "lldb/Target/StopInfo.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Target/UnixSignals.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/ProcessInfo.h"
#include "lldb/Utility/RegisterValue.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <memory>
#include <type_traits>
#include <utility>

using namespace lldb;
using namespace lldb_private;
using namespace llvm::ELF;

// The size of a page on x86_64. This is the alignment of the PT_LOAD segments
// and the unit of the file offsets in the NT_FILE note.
static constexpr uint64_t g_page_size = 4096;

// The largest amount of memory that is read from the process in one go.
static constexpr uint64_t g_max_chunk_size = 16 * 1024 * 1024;

// The largest file that is saved in a NT_LLDB_FILE note.
static constexpr uint64_t g_max_file_size = 64 * 1024 * 1024;

// LLDB file notes contain a NUL-terminated path followed by the file bytes.
// Use a distinct type even for readers that ignore the note owner.
static constexpr uint32_t g_nt_lldb_file = 0x4c4c4446; // "LLDF"

namespace {
using llvm::support::ulittle32_t;

/// Linux appends user_regs_struct and pr_fpvalid to the status prefix.
struct LinuxPrStatusX86_64 {
  ELFLinuxPrStatus status;
  uint8_t pr_reg[27 * sizeof(uint64_t)];
  ulittle32_t pr_fpvalid;
  ulittle32_t padding;
};
static_assert(sizeof(LinuxPrStatusX86_64) == 336);

} // namespace

/// View a serialized ELF structure as bytes.
template <typename T> static llvm::StringRef GetBytes(const T &value) {
  static_assert(std::is_trivially_copyable_v<T>);
  return llvm::StringRef(reinterpret_cast<const char *>(&value), sizeof(T));
}

// The size of the Linux siginfo_t, which is the contents of NT_SIGINFO.
static constexpr size_t g_siginfo_size = 128;

// The size of the XSAVE area when only the x87, SSE and AVX state is present.
// The layout of everything up to here is the same for all processors.
static constexpr size_t g_xsave_avx_size =
    offsetof(XSAVE, ymmh) + sizeof(XSAVE::ymmh);
static_assert(g_xsave_avx_size == 832, "size of the XSAVE area is not correct");

// Read by name from the live context, which can have a different layout
// from the Linux core register context (in particular for remote processes).
static bool ReadRegisterBytes(RegisterContext &ctx, llvm::StringRef name,
                              uint8_t *dst, size_t size) {
  const RegisterInfo *reg = ctx.GetRegisterInfoByName(name);
  RegisterValue value;
  if (!reg || !ctx.ReadRegister(reg, value))
    return false;
  Status error;
  return value.GetAsMemoryData(*reg, dst, size, eByteOrderLittle, error) ==
         size;
}

static bool ReadFXSAVE(RegisterContext &ctx, const RegisterInfo *regs,
                       bool full_tag_word, uint8_t *fxsave) {
  using namespace x86_64_with_base;
  const uint32_t base = regs[k_first_fpr].byte_offset;
  bool have_fp = false;
  for (unsigned i = k_first_fpr; i <= k_last_fpr; ++i) {
    const RegisterInfo &reg = regs[i];
    if (reg.value_regs) // Skip aliases such as mm0 (part of st0).
      continue;
    const uint32_t offset = reg.byte_offset - base;
    assert(offset + reg.byte_size <= sizeof(FXSAVE));
    have_fp |= ReadRegisterBytes(ctx, reg.name, fxsave + offset, reg.byte_size);
  }

  // Live Linux contexts expose the full x87 tag word, but FXSAVE stores
  // one bit per register. The core reader already exposes the abridged form.
  if (full_tag_word) {
    uint8_t *tag = fxsave + offsetof(FXSAVE, ftag);
    llvm::support::endian::write16le(
        tag, FullToAbridgedTagWord(llvm::support::endian::read16le(tag)));
  }
  return have_fp;
}

/// Fill in the XSAVE header and the AVX state of an XSAVE area whose FXSAVE
/// area was already filled in.
///
/// \return
///     True if the process has AVX registers.
static bool ReadXSAVE(RegisterContext &reg_ctx, uint8_t *xsave) {
  bool success = false;
  for (size_t i = 0; i < sizeof(XSAVE::ymmh) / sizeof(YMMHReg); ++i) {
    YMMReg ymm;
    if (!ReadRegisterBytes(reg_ctx, llvm::formatv("ymm{0}", i).str(), ymm.bytes,
                           sizeof(ymm.bytes)))
      continue;
    YMMToXState(ymm, xsave + offsetof(FXSAVE, xmm) + i * sizeof(XMMReg),
                xsave + offsetof(XSAVE, ymmh) + i * sizeof(YMMHReg));
    success = true;
  }
  if (!success)
    return false;

  // Advertise just the state we saved in both XCR0 and XSTATE_BV.
  const uint64_t features =
      static_cast<uint64_t>(XSAVE_HDR::XFeature::FP | XSAVE_HDR::XFeature::SSE |
                            XSAVE_HDR::XFeature::YMM);
  llvm::support::endian::write64le(xsave + offsetof(FXSAVE, xcr0), features);
  llvm::support::endian::write64le(xsave + offsetof(XSAVE, header) +
                                       offsetof(XSAVE_HDR, xstate_bv),
                                   features);
  return true;
}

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

static Status ReadGPRs(RegisterContext &reg_ctx,
                       const RegisterContextLinux_x86_64 &layout,
                       LinuxPrStatusX86_64 &note) {
  // Use the same offsets as RegisterContextLinuxCore_x86. orig_rax is
  // separate from the user-visible register set and may be unavailable.
  using namespace x86_64_with_base;
  assert(sizeof(note.pr_reg) == layout.GetGPRSize());
  const RegisterInfo *regs = layout.GetRegisterInfo();
  for (unsigned i = k_first_gpr; i < k_first_alias; ++i) {
    const RegisterInfo &reg = regs[i];
    if (!ReadRegisterBytes(reg_ctx, reg.name, note.pr_reg + reg.byte_offset,
                           reg.byte_size) &&
        (i == lldb_rip || i == lldb_rsp))
      return Status::FromErrorStringWithFormatv(
          "unable to read {0} for thread {1}", reg.name,
          note.status.pr_pid.value());
  }
  const RegisterInfo &orig = layout.GetOrigAxInfo();
  uint8_t *syscall = note.pr_reg + orig.byte_offset;
  if (!ReadRegisterBytes(reg_ctx, orig.name, syscall, orig.byte_size))
    llvm::support::endian::write64le(syscall, UINT64_MAX);
  return Status();
}

std::optional<std::string>
ELFCoreFileBuilder::ReadProcessFile(llvm::StringRef path) {
  PlatformSP platform_sp = m_process_sp->GetTarget().GetPlatform();
  if (!platform_sp)
    return std::nullopt;

  Status error;
  const lldb::user_id_t fd = platform_sp->OpenFile(
      FileSpec(path), File::eOpenOptionReadOnly, 0, error);
  if (fd == UINT64_MAX || error.Fail())
    return std::nullopt;

  // The files in /proc don't have a size, so read until the end is reached.
  std::optional<std::string> contents = std::string();
  std::vector<char> buffer(64 * 1024);
  while (true) {
    const uint64_t bytes_read = platform_sp->ReadFile(
        fd, contents->size(), buffer.data(), buffer.size(), error);
    if (error.Fail() || bytes_read > buffer.size() ||
        bytes_read > g_max_file_size - contents->size()) {
      contents.reset();
      break;
    }
    if (bytes_read == 0)
      break;
    contents->append(buffer.data(), bytes_read);
  }
  platform_sp->CloseFile(fd, error);
  return contents;
}

std::optional<MemoryRegionInfos>
ELFCoreFileBuilder::GetMappedFilesFromProcMaps() {
  // The files in /proc only describe our process if it is still around.
  const lldb::pid_t pid = m_process_sp->GetID();
  if (!m_process_sp->IsLiveDebugSession() || pid == LLDB_INVALID_PROCESS_ID)
    return std::nullopt;

  std::optional<std::string> maps =
      ReadProcessFile(llvm::formatv("/proc/{0}/maps", pid).str());
  if (!maps)
    return std::nullopt;

  // A remote process can have the same PID as an unrelated process on
  // the platform. Check the mappings before including any procfs data.
  MemoryRegionInfos files;
  auto it = m_regions.begin();
  bool valid = true;
  ParseLinuxMapRegions(*maps, [&](llvm::Expected<MemoryRegionInfo> mapping) {
    if (!mapping) {
      llvm::consumeError(mapping.takeError());
      valid = false;
      return false;
    }
    // Some stubs report PROT_NONE mappings (e.g. stack guards) as holes.
    if (it != m_regions.end() && it->GetRange() == mapping->GetRange())
      ++it;
    else if (mapping->GetLLDBPermissions() != 0) {
      valid = false;
      return false;
    }
    if (mapping->GetFileOffset())
      files.push_back(std::move(*mapping));
    return true;
  });
  if (!valid || files.empty() || it != m_regions.end())
    return std::nullopt;

  m_proc_maps = std::move(maps);
  return files;
}

MemoryRegionInfos ELFCoreFileBuilder::GetMappedFilesFromModules() {
  MemoryRegionInfos files;
  Target &target = m_process_sp->GetTarget();
  for (const MemoryRegionInfo &region : m_regions) {
    llvm::StringRef name = region.GetName().GetStringRef();
    if (name.empty() || name.starts_with("["))
      continue;

    if (region.GetFileOffset()) {
      files.push_back(region);
      continue;
    }

    // Infer the file offset from the module's loaded sections.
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
          file_offset % g_page_size != 0)
        continue;
      files.push_back(region);
      files.back().SetFileOffset(file_offset);
      break;
    }
  }
  return files;
}

void ELFCoreFileBuilder::AddMappedFiles() {
  if (m_mapped_files.empty())
    return;

  // NT_FILE stores all mapping triples before the NUL-terminated paths.
  std::string desc;
  llvm::raw_string_ostream os(desc);
  llvm::support::endian::Writer writer(os, ELFT::Endianness);
  writer.write<uint64_t>(m_mapped_files.size());
  writer.write(g_page_size);
  for (const MemoryRegionInfo &file : m_mapped_files) {
    writer.write(file.GetRange().GetRangeBase());
    writer.write(file.GetRange().GetRangeEnd());
    writer.write(*file.GetFileOffset() / g_page_size);
  }
  for (const MemoryRegionInfo &file : m_mapped_files)
    os << file.GetName().GetStringRef() << '\0';
  AddNote("CORE", NT_FILE, desc);
}

void ELFCoreFileBuilder::AddLinuxFiles() {
  // Save procfs files only when the mappings matched the inferior.
  if (!m_proc_maps)
    return;

  const std::string proc_dir =
      llvm::formatv("/proc/{0}/", m_process_sp->GetID()).str();
  for (llvm::StringRef name : {"maps", "status", "stat"}) {
    std::string path = proc_dir + name.str();
    std::optional<std::string> contents =
        name == "maps" ? std::move(m_proc_maps) : ReadProcessFile(path);
    if (!contents || contents->empty())
      continue;
    std::string desc = path;
    desc.push_back('\0');
    desc += *contents;
    AddNote("LLDB", g_nt_lldb_file, desc);
  }
}

// Like Minidump, report debugger stops (e.g. breakpoints) as SIGTRAP.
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
  Status error = m_process_sp->GetMemoryRegions(m_regions);
  if (error.Fail())
    return error;

  auto threads = m_process_sp->CalculateCoreFileThreadList(m_save_core_options);
  if (threads.empty())
    return Status::FromErrorString("no threads to save");

  SelectFirstThread(threads, m_process_sp->GetThreadList().GetSelectedThread());

  if (auto files = GetMappedFilesFromProcMaps())
    m_mapped_files = std::move(*files);
  else
    m_mapped_files = GetMappedFilesFromModules();

  // Use one snapshot across all threads. For live processes the platform
  // can only be trusted if its /proc maps matched the inferior.
  ProcessInstanceInfo info;
  if ((!m_proc_maps && m_process_sp->IsLiveDebugSession()) ||
      !m_process_sp->GetProcessInfo(info)) {
    info.Clear();
    info.SetProcessID(m_process_sp->GetID());
    if (ModuleSP exe = m_process_sp->GetTarget().GetExecutableModule())
      info.SetExecutableFile(exe->GetFileSpec(), false);
  }

  RegisterContextLinux_x86_64 layout(
      m_process_sp->GetTarget().GetArchitecture());
  const int sigtrap =
      m_process_sp->GetUnixSignals()->GetSignalNumberFromName("SIGTRAP");
  for (const ThreadSP &thread : threads) {
    RegisterContextSP reg_ctx = thread->GetRegisterContext();
    if (!reg_ctx)
      return Status::FromErrorStringWithFormatv(
          "unable to get the register context of thread {0}", thread->GetID());

    LinuxPrStatusX86_64 note = {};
    const int signo = GetStopSignal(*thread, sigtrap);
    note.status = ELFLinuxPrStatus::Populate(info, thread->GetID(), signo);
    error = ReadGPRs(*reg_ctx, layout, note);
    if (error.Fail())
      return error;

    std::array<uint8_t, g_xsave_avx_size> xsave = {};
    note.pr_fpvalid =
        ReadFXSAVE(*reg_ctx, layout.GetRegisterInfo(),
                   m_process_sp->IsLiveDebugSession(), xsave.data());

    AddNote("CORE", NT_PRSTATUS, GetBytes(note));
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

    if (note.pr_fpvalid) {
      AddNote("CORE", NT_FPREGSET, GetBytes(xsave).take_front(sizeof(FXSAVE)));
      if (ReadXSAVE(*reg_ctx, xsave.data()))
        AddNote("LINUX", NT_X86_XSTATE, GetBytes(xsave));
    }
  }

  AddLinuxFiles();
  return Status();
}

/// Add the pages that contain the \a size bytes at \a addr to \a ranges.
static void AddPages(RangeVector<lldb::addr_t, lldb::addr_t> &ranges,
                     lldb::addr_t addr, uint64_t size) {
  const lldb::addr_t start = llvm::alignDown(addr, g_page_size);
  const lldb::addr_t end = llvm::alignTo(addr + size, g_page_size);
  if (end > start)
    ranges.Append(start, end - start);
}

void ELFCoreFileBuilder::AddModuleMemoryRanges(MemoryRanges &ranges) {
  // The build ID of a module is found through the ELF header and the program
  // headers at the start of the file. Like the kernel, we assume that all of
  // it is in the first page.
  for (const MemoryRegionInfo &file : m_mapped_files) {
    if (file.GetFileOffset() != 0)
      continue;
    const addr_t start = file.GetRange().GetRangeBase();
    uint8_t magic[sizeof(ElfMagic) - 1];
    Status error;
    if (m_process_sp->ReadMemory(start, magic, sizeof(magic), error) ==
            sizeof(magic) &&
        elf::ELFHeader::MagicBytesMatch(magic))
      AddPages(ranges, start, g_page_size);
  }

  // The vDSO is not backed by a file, so the only place its contents can come
  // from is the core file.
  const AuxVector auxv(m_process_sp->GetAuxvData());
  if (std::optional<uint64_t> vdso_addr =
          auxv.GetAuxValue(AuxVector::AUXV_AT_SYSINFO_EHDR)) {
    for (const MemoryRegionInfo &region : m_regions)
      if (region.GetRange().Contains(*vdso_addr) &&
          region.GetMapped() == MemoryRegionInfo::eYes)
        ranges.Append(region.GetRange());
  }
  AddDynamicLoaderMemoryRanges(ranges);
}

void ELFCoreFileBuilder::AddDynamicLoaderMemoryRanges(MemoryRanges &ranges) {
  // The POSIX dynamic loader already includes the executable's DT_DEBUG
  // entry in the save ranges. ELF readers also need the data it points to.
  Target &target = m_process_sp->GetTarget();
  addr_t location = m_process_sp->GetImageInfoAddress();
  if (location == LLDB_INVALID_ADDRESS) {
    ModuleSP exe = target.GetExecutableModule();
    if (!exe || !exe->GetObjectFile())
      return;
    location =
        exe->GetObjectFile()->GetImageInfoAddress(&target).GetLoadAddress(
            &target);
    if (location == LLDB_INVALID_ADDRESS)
      return;
  }

  // r_debug starts with a version word padded to pointer size, followed
  // by r_map, r_brk, r_state, and r_ldbase.
  Status error;
  constexpr size_t ptr_size = sizeof(ELFT::Addr);
  addr_t debug =
      m_process_sp->ReadUnsignedIntegerFromMemory(location, ptr_size, 0, error);
  if (!debug)
    return;
  AddPages(ranges, debug, 5 * ptr_size);
  addr_t addr = m_process_sp->ReadUnsignedIntegerFromMemory(debug + ptr_size,
                                                            ptr_size, 0, error);

  // Corrupt link maps can contain cycles or an unterminated chain.
  llvm::DenseSet<addr_t> seen;
  while (addr && seen.size() < 65536 && seen.insert(addr).second) {
    ELFLinkMap<ELFT::Addr> map;
    if (m_process_sp->ReadMemory(addr, &map, sizeof(map), error) != sizeof(map))
      break;
    AddPages(ranges, addr, sizeof(map));
    if (map.l_name) {
      std::string path;
      m_process_sp->ReadCStringFromMemory(map.l_name, path, error);
      if (error.Success())
        AddPages(ranges, map.l_name, path.size() + 1);
    }
    addr = map.l_next;
  }
}

Status ELFCoreFileBuilder::AddMemoryList() {
  llvm::Expected<CoreFileMemoryRanges> ranges_or_err =
      m_save_core_options.GetMemoryRegionsToSave();
  if (!ranges_or_err)
    return Status::FromError(ranges_or_err.takeError());

  MemoryRanges ranges;
  for (const auto &entry : *ranges_or_err)
    ranges.Append(entry.data.range.start(), entry.data.range.size());

  // ELF has no module list. Save enough loader state to symbolize stacks,
  // except for a memory-only request, which must not pull in other pages.
  if (m_save_core_options.GetStyle() != eSaveCoreCustomOnly ||
      m_save_core_options.HasSpecifiedThreads())
    AddModuleMemoryRanges(ranges);
  ranges.Sort();
  ranges.CombineConsecutiveRanges();

  // Create a segment for every memory region of the process, so the core file
  // describes all of the address space. The contents of a segment are either
  // saved completely or not at all, so regions that are only partially saved
  // are split into multiple segments.
  // Keep headers in memory until we know how many bytes were readable.
  ELFT::Phdr &notes = m_program_headers.emplace_back();
  notes.p_type = PT_NOTE;
  notes.p_filesz = m_notes.size();
  notes.p_align = 4;

  const size_t num_ranges = ranges.GetSize();
  size_t range_idx = 0;
  for (const MemoryRegionInfo &region : m_regions) {
    if (region.GetMapped() != MemoryRegionInfo::eYes)
      continue;
    const lldb::addr_t region_end = region.GetRange().GetRangeEnd();
    lldb::addr_t addr = region.GetRange().GetRangeBase();
    const uint32_t flags =
        (region.GetReadable() == MemoryRegionInfo::eYes ? PF_R : 0) |
        (region.GetWritable() == MemoryRegionInfo::eYes ? PF_W : 0) |
        (region.GetExecutable() == MemoryRegionInfo::eYes ? PF_X : 0);
    auto add_segment = [&](lldb::addr_t end, bool save) {
      if (addr >= end)
        return;
      ELFT::Phdr &load = m_program_headers.emplace_back();
      load.p_type = PT_LOAD;
      load.p_flags = flags;
      load.p_vaddr = addr;
      load.p_memsz = end - addr;
      load.p_filesz = save ? end - addr : 0;
      load.p_align = g_page_size;
      addr = end;
    };

    // The ranges to save and the regions are both sorted by address. A range
    // can cover more than one region.
    while (range_idx < num_ranges &&
           ranges.GetEntryRef(range_idx).GetRangeEnd() <= addr)
      ++range_idx;
    for (size_t i = range_idx; i < num_ranges; ++i) {
      const MemoryRanges::Entry &range = ranges.GetEntryRef(i);
      if (range.GetRangeBase() >= region_end)
        break;
      add_segment(std::max(range.GetRangeBase(), addr), false);
      add_segment(std::min(range.GetRangeEnd(), region_end), true);
    }
    add_segment(region_end, false);
  }
  return Status();
}

void ELFCoreFileBuilder::WriteMemory(llvm::raw_fd_ostream &os,
                                     ELFT::Phdr &segment,
                                     DataBufferHeap &buffer) {
  Log *log = GetLog(LLDBLog::Object);
  const lldb::addr_t end = segment.p_vaddr + segment.p_memsz;
  lldb::addr_t addr = segment.p_vaddr;
  segment.p_filesz = 0;
  while (addr < end && !os.has_error()) {
    const size_t bytes_to_read =
        std::min<uint64_t>(end - addr, buffer.GetByteSize());
    Status error;
    const size_t bytes_read = m_process_sp->ReadMemoryFromInferior(
        addr, buffer.GetBytes(), bytes_to_read, error);
    if (bytes_read > 0) {
      // Seek over unreadable pages. Leave holes in the file for interior
      // gaps and exclude trailing gaps from p_filesz.
      const uint64_t offset = segment.p_offset + (addr - segment.p_vaddr);
      if (os.tell() != offset)
        os.seek(offset);
      os.write(reinterpret_cast<const char *>(buffer.GetBytes()), bytes_read);
      addr += bytes_read;
      segment.p_filesz = addr - segment.p_vaddr;
    }
    if (bytes_read < bytes_to_read) {
      // Skip to the next page, which might be readable.
      const lldb::addr_t next_addr =
          addr + std::min(end - addr, g_page_size - addr % g_page_size);
      LLDB_LOG(log, "failed to read memory [{0:x}-{1:x}): {2}", addr, next_addr,
               error);
      addr = next_addr;
    }
  }
}

void ELFCoreFileBuilder::WriteCore(llvm::raw_fd_ostream &os) {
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
  ehdr.e_machine = EM_X86_64;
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
  for (const auto &load : loads)
    buffer_size = std::max<uint64_t>(buffer_size, load.p_filesz);
  DataBufferHeap buffer(std::min(buffer_size, g_max_chunk_size), 0);
  Progress progress("Saving ELF core file", "", count - 1);
  for (auto &load : loads) {
    progress.Increment();
    // p_offset and p_vaddr must be congruent modulo p_align, even for
    // unaligned custom ranges and segments with no file contents.
    offset += (load.p_vaddr - offset) % g_page_size;
    load.p_offset = offset;
    if (!load.p_filesz)
      continue;
    WriteMemory(os, load, buffer);
    if (os.has_error())
      return;
    offset += load.p_filesz;
  }

  os.seek(0);
  os << GetBytes(ehdr);
  for (const auto &header : m_program_headers)
    os << GetBytes(header);
  os << m_notes;
  if (ehdr.e_shoff) {
    os.seek(ehdr.e_shoff);
    os << GetBytes(shdr);
  }
}

Status ELFCoreFileBuilder::DumpFile() {
  // Only replace the destination once the entire dump has been written.
  const std::string path = m_save_core_options.GetOutputFile()->GetPath();
  using namespace llvm::sys::fs;
  auto file = TempFile::create(path + "-%%%%%%", owner_read | owner_write);
  if (!file)
    return Status::FromError(file.takeError());
  {
    llvm::raw_fd_ostream os(file->FD, /*shouldClose=*/false);
    WriteCore(os);
    os.flush();
    if (os.has_error()) {
      auto ec = os.error();
      os.clear_error();
      return Status::FromError(
          llvm::joinErrors(llvm::errorCodeToError(ec), file->discard()));
    }
  }
  return Status::FromError(file->keep(path));
}
