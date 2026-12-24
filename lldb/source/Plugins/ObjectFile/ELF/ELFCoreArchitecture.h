//===-- ELFCoreArchitecture.h -----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_OBJECTFILE_ELF_ELFCOREARCHITECTURE_H
#define LLDB_SOURCE_PLUGINS_OBJECTFILE_ELF_ELFCOREARCHITECTURE_H

#include "lldb/lldb-forward.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <cstdint>
#include <string>
#include <vector>

namespace lldb_private {

/// Linux interleaves process-wide notes between NT_PRSTATUS and the
/// remaining register sets of the first thread.
struct ELFCoreThreadNotes {
  struct RegisterSet {
    llvm::StringRef owner;
    uint32_t type;
    std::string data;
  };
  std::string prstatus;
  std::vector<RegisterSet> registers;
};

/// Target-specific parts of an ELF64 little-endian core.
struct ELFCoreArchitecture {
  uint16_t machine;
  uint64_t page_size;
  llvm::Expected<ELFCoreThreadNotes> (*read_thread_notes)(
      Thread &thread, const ProcessInstanceInfo &info, int signo);

  static const ELFCoreArchitecture *Find(const ArchSpec &arch);
};

} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_OBJECTFILE_ELF_ELFCOREARCHITECTURE_H
