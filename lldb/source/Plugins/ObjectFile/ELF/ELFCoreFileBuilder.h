//===-- ELFCoreFileBuilder.h ------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_OBJECTFILE_ELF_ELFCOREFILEBUILDER_H
#define LLDB_SOURCE_PLUGINS_OBJECTFILE_ELF_ELFCOREFILEBUILDER_H

#include "lldb/Symbol/SaveCoreOptions.h"
#include "lldb/Target/MemoryRegionInfo.h"
#include "lldb/Utility/RangeMap.h"
#include "lldb/Utility/Status.h"
#include "lldb/lldb-forward.h"
#include "lldb/lldb-types.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Object/ELFTypes.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace llvm {
class raw_fd_ostream;
}

namespace lldb_private {

class DataBufferHeap;

/// Write a Linux x86-64 ELF core. The PT_NOTE segment contains the process
/// and thread state. PT_LOAD segments describe the entire address space,
/// including mappings whose contents were omitted by SaveCoreOptions.
class ELFCoreFileBuilder {
public:
  explicit ELFCoreFileBuilder(SaveCoreOptions &options)
      : m_process_sp(options.GetProcess()), m_save_core_options(options) {}

  Status AddNotes();
  Status AddMemoryList();
  Status DumpFile();

private:
  using ELFT = llvm::object::ELF64LE;

  using MemoryRanges = RangeVector<lldb::addr_t, lldb::addr_t>;

  void AddNote(llvm::StringRef owner, uint32_t type, llvm::StringRef desc);

  void AddSiginfo(Thread &thread, int signo);
  void AddMappedFiles();
  void AddLinuxFiles();

  /// Read a file from the system the process is running on.
  std::optional<std::string> ReadProcessFile(llvm::StringRef path);
  /// Get the files mapped into the process from /proc/<pid>/maps.
  std::optional<MemoryRegionInfos> GetMappedFilesFromProcMaps();
  /// Get the files mapped into the process from the memory regions of the
  /// process and the modules of the target.
  MemoryRegionInfos GetMappedFilesFromModules();

  /// Add the memory that is needed to find and identify the modules of the
  /// process to \a ranges.
  void AddModuleMemoryRanges(MemoryRanges &ranges);
  /// Add the memory the dynamic loader keeps its list of modules in to
  /// \a ranges.
  void AddDynamicLoaderMemoryRanges(MemoryRanges &ranges);

  void WriteMemory(llvm::raw_fd_ostream &os, ELFT::Phdr &segment,
                   DataBufferHeap &buffer);
  void WriteCore(llvm::raw_fd_ostream &os);

  lldb::ProcessSP m_process_sp;
  SaveCoreOptions &m_save_core_options;

  /// The contents of the PT_NOTE segment.
  std::string m_notes;
  std::vector<ELFT::Phdr> m_program_headers;
  /// The contents of /proc/<pid>/maps, if it could be read and it matches the
  /// memory regions of the process.
  std::optional<std::string> m_proc_maps;
  /// The memory regions of the process.
  MemoryRegionInfos m_regions;
  /// The files that are mapped into the process.
  MemoryRegionInfos m_mapped_files;
};

} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_OBJECTFILE_ELF_ELFCOREFILEBUILDER_H
