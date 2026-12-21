//===-- ELFLinuxCoreNotes.h -------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Layout of the process wide and per thread notes found in Linux ELF core
/// files. These are shared between the code that reads ELF core files
/// (ProcessElfCore) and the code that writes them (ObjectFileELF::SaveCore).
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_UTILITY_ELFLINUXCORENOTES_H
#define LLDB_SOURCE_PLUGINS_PROCESS_UTILITY_ELFLINUXCORENOTES_H

#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/Status.h"
#include "lldb/lldb-enumerations.h"
#include "lldb/lldb-forward.h"
#include "llvm/Support/Endian.h"

#include <cstddef>
#include <cstdint>
#include <optional>

// The writer emits these structures directly. Use little-endian fields and
// explicit padding for the Linux x86-64 layout on every host.
struct compat_timeval {
  alignas(8) llvm::support::ulittle64_t tv_sec;
  alignas(8) llvm::support::ulittle64_t tv_usec;
};

namespace lldb_private {
class ProcessInstanceInfo;
}

// PRSTATUS structure's size differs based on architecture.
// This is the layout in the x86-64 arch.
// In the i386 case we parse it manually and fill it again
// in the same structure
// The gp registers are also a part of this struct, but they are handled
// separately

#undef si_signo
#undef si_code
#undef si_errno

struct ELFLinuxPrStatus {
  llvm::support::little32_t si_signo;
  llvm::support::little32_t si_code;
  llvm::support::little32_t si_errno;

  llvm::support::little16_t pr_cursig;
  llvm::support::ulittle16_t padding;

  alignas(8) llvm::support::ulittle64_t pr_sigpend;
  alignas(8) llvm::support::ulittle64_t pr_sighold;

  llvm::support::ulittle32_t pr_pid;
  llvm::support::ulittle32_t pr_ppid;
  llvm::support::ulittle32_t pr_pgrp;
  llvm::support::ulittle32_t pr_sid;

  compat_timeval pr_utime;
  compat_timeval pr_stime;
  compat_timeval pr_cutime;
  compat_timeval pr_cstime;

  ELFLinuxPrStatus();

  lldb_private::Status Parse(const lldb_private::DataExtractor &data,
                             const lldb_private::ArchSpec &arch);

  // Reuse one process snapshot for all threads in a core file.
  static ELFLinuxPrStatus
  Populate(const lldb_private::ProcessInstanceInfo &info, lldb::tid_t tid,
           int signo);

  // Return the bytesize of the structure
  // 64 bit - just sizeof
  // 32 bit - hardcoded because we are reusing the struct, but some of the
  // members are smaller -
  // so the layout is not the same
  static size_t GetSize(const lldb_private::ArchSpec &arch);
};

static_assert(offsetof(ELFLinuxPrStatus, pr_cursig) == 12);
static_assert(offsetof(ELFLinuxPrStatus, pr_pid) == 32);
static_assert(sizeof(ELFLinuxPrStatus) == 112,
              "sizeof ELFLinuxPrStatus is not correct!");

// PRPSINFO structure's size differs based on architecture.
// This is the layout in the x86-64 arch case.
// In the i386 case we parse it manually and fill it again
// in the same structure
struct ELFLinuxPrPsInfo {
  char pr_state;
  char pr_sname;
  char pr_zomb;
  char pr_nice;
  llvm::support::ulittle32_t padding;
  alignas(8) llvm::support::ulittle64_t pr_flag;
  llvm::support::ulittle32_t pr_uid;
  llvm::support::ulittle32_t pr_gid;
  llvm::support::little32_t pr_pid;
  llvm::support::little32_t pr_ppid;
  llvm::support::little32_t pr_pgrp;
  llvm::support::little32_t pr_sid;
  char pr_fname[16];  // Filename of executable
  char pr_psargs[80]; // Initial part of arg list

  ELFLinuxPrPsInfo();

  lldb_private::Status Parse(const lldb_private::DataExtractor &data,
                             const lldb_private::ArchSpec &arch);

  static std::optional<ELFLinuxPrPsInfo>
  Populate(const lldb_private::ProcessInstanceInfo &info,
           lldb::StateType state);

  // Return the bytesize of the structure
  // 64 bit - just sizeof
  // 32 bit - hardcoded because we are reusing the struct, but some of the
  // members are smaller -
  // so the layout is not the same
  static size_t GetSize(const lldb_private::ArchSpec &arch);
};

static_assert(offsetof(ELFLinuxPrPsInfo, pr_pid) == 24);
static_assert(offsetof(ELFLinuxPrPsInfo, pr_fname) == 40);
static_assert(offsetof(ELFLinuxPrPsInfo, pr_psargs) == 56);
static_assert(sizeof(ELFLinuxPrPsInfo) == 136,
              "sizeof ELFLinuxPrPsInfo is not correct!");

#endif // LLDB_SOURCE_PLUGINS_PROCESS_UTILITY_ELFLINUXCORENOTES_H
