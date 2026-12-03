//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/NVGPU/CubinName.h"
#include "lldb/Utility/Log.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/DebugInfo/DWARF/DWARFContext.h"
#include "llvm/DebugInfo/DWARF/DWARFUnit.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include <memory>

using namespace lldb_private;
using namespace lldb_private::nvgpu;

/// st_other bit that marks a kernel entry in a cubin's symbol table, from the
/// CUDA ABI. On a data symbol the same bit means STO_CUDA_UNIFIED_OBJECT, so
/// only test it on functions.
static constexpr uint8_t STO_CUDA_ENTRY = 0x10;

/// Get the name of the source file a cubin was compiled from, without its
/// directory or extension, from the name of its first compile unit.
///
/// Only a cubin built with -G has a compile unit. The line table of a cubin
/// built with -lineinfo alone does not say which of its files is the main one,
/// and a header can come first.
///
/// \param[in] elf
///     The parsed cubin.
///
/// \param[in] log
///     The log to report errors reading the cubin's debug information to, or
///     null.
///
/// \return
///     The name, or std::nullopt if the cubin has no compile unit.
static std::optional<std::string>
GetCubinSourceName(const llvm::object::ELF64LEObjectFile &elf, Log *log) {
  auto log_error = [log](llvm::Error error) {
    LLDB_LOG_ERROR(log, std::move(error), "GetCubinSourceName(). {0}");
  };
  // The image is already relocated, and LLVM does not know R_CUDA relocations.
  std::unique_ptr<llvm::DWARFContext> dwarf = llvm::DWARFContext::create(
      elf, llvm::DWARFContext::ProcessDebugRelocations::Ignore,
      /*L=*/nullptr, /*DWPName=*/"", log_error, log_error);
  llvm::DWARFContext::compile_unit_range units = dwarf->compile_units();
  if (units.empty())
    return std::nullopt;
  const char *path = llvm::dwarf::toString(
      (*units.begin())->getUnitDIE().find(llvm::dwarf::DW_AT_name), nullptr);
  if (!path)
    return std::nullopt;
  llvm::StringRef name = llvm::sys::path::stem(path);
  if (name.empty())
    return std::nullopt;
  return name.str();
}

/// Get the qualified name of a function, without its parameters, template
/// arguments, or anonymous namespaces, to name a cubin after.
///
/// \param[in] symbol_name
///     The function's symbol name, mangled or not.
///
/// \return
///     The demangled name, \a symbol_name itself if it is not an Itanium
///     mangled name, or std::nullopt if it is one that does not demangle.
static std::optional<std::string>
GetCubinFunctionName(llvm::StringRef symbol_name) {
  if (!symbol_name.starts_with("_Z"))
    return symbol_name.str();

  // The demangler points into the name it parsed until it is destroyed.
  std::string mangled_name = symbol_name.str();
  llvm::ItaniumPartialDemangler demangler;
  if (demangler.partialDemangle(mangled_name.c_str()))
    return std::nullopt;
  std::unique_ptr<char, llvm::FreeDeleter> base_name(
      demangler.getFunctionBaseName(nullptr, nullptr));
  if (!base_name)
    return std::nullopt;
  std::unique_ptr<char, llvm::FreeDeleter> context(
      demangler.getFunctionDeclContextName(nullptr, nullptr));
  std::string name =
      context && *context
          ? llvm::formatv("{0}::{1}", context.get(), base_name.get()).str()
          : std::string(base_name.get());
  // An anonymous namespace would put spaces and parentheses in the name.
  constexpr llvm::StringLiteral anonymous_namespace = "(anonymous namespace)::";
  for (size_t pos = name.find(anonymous_namespace); pos != std::string::npos;
       pos = name.find(anonymous_namespace))
    name.erase(pos, anonymous_namespace.size());
  llvm::replace(name, '/', '_');
  return name;
}

std::optional<std::string> lldb_private::nvgpu::GetCubinBaseName(
    const llvm::object::ELF64LEObjectFile &elf, Log *log) {
  if (std::optional<std::string> source_name = GetCubinSourceName(elf, log))
    return source_name;

  std::optional<llvm::StringRef> first_global;
  for (const llvm::object::ELFSymbolRef &symbol : elf.symbols()) {
    // Take the symbol's type, st_other and binding from its entry: the
    // ELFSymbolRef accessors for them abort the process on a symbol table that
    // cannot be read, which a cubin in a damaged core file can have.
    llvm::Expected<const llvm::object::ELF64LE::Sym *> entry =
        elf.getSymbol(symbol.getRawDataRefImpl());
    if (!entry) {
      // An entry cannot be read only when its whole table cannot.
      LLDB_LOG_ERROR(log, entry.takeError(),
                     "GetCubinBaseName(). Failed to read symbol table: {0}");
      break;
    }
    if ((*entry)->getType() != llvm::ELF::STT_FUNC)
      continue;
    llvm::Expected<uint32_t> flags = symbol.getFlags();
    if (!flags) {
      LLDB_LOG_ERROR(log, flags.takeError(),
                     "GetCubinBaseName(). Failed to get symbol flags: {0}");
      continue;
    }
    // A cubin must not be named after a function it only calls, like vprintf.
    if (*flags & llvm::object::SymbolRef::SF_Undefined)
      continue;
    llvm::Expected<llvm::StringRef> name = symbol.getName();
    if (!name) {
      LLDB_LOG_ERROR(log, name.takeError(),
                     "GetCubinBaseName(). Failed to get symbol name: {0}");
      continue;
    }
    if ((*entry)->st_other & STO_CUDA_ENTRY)
      return GetCubinFunctionName(*name);
    if (!first_global && (*entry)->getBinding() != llvm::ELF::STB_LOCAL)
      first_global = *name;
  }
  if (!first_global)
    return std::nullopt;
  return GetCubinFunctionName(*first_global);
}

std::string CubinModuleNames::GetUniqueName(llvm::StringRef base_name) {
  // A suffix can make the name of another base name: the second "main" and
  // the first "main-2" both make "main-2.cubin". Skip the names given out.
  uint32_t &times_named = m_base_name_counts[base_name];
  for (;;) {
    ++times_named;
    std::string name =
        times_named == 1
            ? (base_name + ".cubin").str()
            : llvm::formatv("{0}-{1}.cubin", base_name, times_named).str();
    if (m_names.insert(name).second)
      return name;
  }
}
