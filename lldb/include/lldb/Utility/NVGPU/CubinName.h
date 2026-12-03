//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Names for the modules of cubins, shared by live debugging and GPU cores so
/// that a cubin's module has the same name in both.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_UTILITY_NVGPU_CUBINNAME_H
#define LLDB_UTILITY_NVGPU_CUBINNAME_H

#include "lldb/lldb-forward.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Object/ELFObjectFile.h"
#include <cstdint>
#include <optional>
#include <string>

namespace lldb_private::nvgpu {

/// Get the name to show a cubin by: the source file it was compiled from if
/// it has a compile unit, or else its first kernel entry, or else its first
/// defined global function.
///
/// The name is only a label for users. Nothing may map it back to a kernel or
/// source file, or find a cubin by a name derived from one.
///
/// \param[in] elf
///     The parsed cubin.
///
/// \param[in] log
///     The log to report errors reading the cubin to, or null.
///
/// \return
///     The name, without a file extension, or std::nullopt if the cubin has
///     nothing to name it after or that function's name does not demangle.
std::optional<std::string>
GetCubinBaseName(const llvm::object::ELF64LEObjectFile &elf, Log *log);

/// Makes the names of cubin modules unique, so that no name is given out
/// twice.
class CubinModuleNames {
public:
  /// Get the module name of the next cubin with a base name.
  ///
  /// \param[in] base_name
  ///     The cubin's base name, usually from GetCubinBaseName.
  ///
  /// \return
  ///     "<base_name>.cubin" the first time, and "<base_name>-<n>.cubin" after
  ///     that, with <n> counting up from 2 past any name given out before,
  ///     such as to a cubin whose base name is "<base_name>-2".
  std::string GetUniqueName(llvm::StringRef base_name);

private:
  /// How many names have been tried for each base name.
  llvm::StringMap<uint32_t> m_base_name_counts;
  /// The names given out.
  llvm::StringSet<> m_names;
};

} // namespace lldb_private::nvgpu

#endif // LLDB_UTILITY_NVGPU_CUBINNAME_H
