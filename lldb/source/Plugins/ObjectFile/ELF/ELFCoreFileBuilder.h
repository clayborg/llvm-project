//===-- ELFCoreFileBuilder.h ------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_OBJECTFILE_ELF_ELFCOREFILEBUILDER_H
#define LLDB_SOURCE_PLUGINS_OBJECTFILE_ELF_ELFCOREFILEBUILDER_H

#include "ELFCoreArchitecture.h"
#include "lldb/Symbol/SaveCoreOptions.h"
#include "lldb/Target/MemoryRegionInfo.h"
#include "lldb/Utility/Status.h"
#include "lldb/lldb-forward.h"
#include "lldb/lldb-types.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Object/ELFTypes.h"

#include <cstdint>
#include <string>
#include <vector>

namespace llvm {
class raw_fd_ostream;
}

namespace lldb_private {

class DataBufferHeap;

/// Write a Linux ELF64 little-endian core. The PT_NOTE segment contains the
/// process and thread state. Each mapping has a full-sized PT_LOAD, with
/// unreadable pages represented by sparse holes.
class ELFCoreFileBuilder {
public:
  ELFCoreFileBuilder(SaveCoreOptions &options, const ELFCoreArchitecture &arch)
      : m_process_sp(options.GetProcess()), m_save_core_options(options),
        m_arch(arch), m_page_size(arch.page_size) {}

  Status Save();

private:
  Status AddNotes();
  void AddMemoryList();
  llvm::Error WriteFile(int fd);

  using ELFT = llvm::object::ELF64LE;

  void AddNote(llvm::StringRef owner, uint32_t type, llvm::StringRef desc);

  void AddSiginfo(Thread &thread, int signo);
  void AddMappedFiles();
  MemoryRegionInfos GetMappedFiles();

  void WriteMemory(llvm::raw_fd_ostream &os, const ELFT::Phdr &segment,
                   DataBufferHeap &buffer);
  llvm::Error WriteCore(int fd);

  lldb::ProcessSP m_process_sp;
  SaveCoreOptions &m_save_core_options;
  const ELFCoreArchitecture &m_arch;
  uint64_t m_page_size;

  /// The contents of the PT_NOTE segment.
  std::string m_notes;
  std::vector<ELFT::Phdr> m_program_headers;
  /// The memory regions of the process.
  MemoryRegionInfos m_regions;
};

} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_OBJECTFILE_ELF_ELFCOREFILEBUILDER_H
