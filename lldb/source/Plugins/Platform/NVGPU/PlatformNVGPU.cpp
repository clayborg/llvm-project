//===-- PlatformNVGPU.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PlatformNVGPU.h"
#include "cudadebugger.h"
#include "lldb/Breakpoint/Breakpoint.h"
#include "lldb/Breakpoint/BreakpointLocation.h"
#include "lldb/Breakpoint/BreakpointResolver.h"
#include "lldb/Core/Address.h"
#include "lldb/Core/Mangled.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/SearchFilter.h"
#include "lldb/Symbol/Block.h"
#include "lldb/Symbol/CompileUnit.h"
#include "lldb/Symbol/Function.h"
#include "lldb/Symbol/Symbol.h"
#include "lldb/Symbol/SymbolContext.h"
#include "lldb/Symbol/Symtab.h"
#include "lldb/Target/ABI.h"
#include "lldb/Target/ExecutionContext.h"
#include "lldb/Target/Language.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/RegisterContext.h"
#include "lldb/Target/StackFrame.h"
#include "lldb/Target/StopInfo.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Target/ThreadList.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/NVGPU/ThreadCoords.h"
#include "lldb/Utility/RegisterValue.h"
#include "lldb/Utility/Stream.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Path.h"
#include "llvm/TargetParser/Triple.h"

#include <cinttypes>
#include <limits>
#include <map>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::platform_NVGPU;

LLDB_PLUGIN_DEFINE(PlatformNVGPU)

namespace {
#define LLDB_PROPERTIES_platformnvgpuuser
#include "PlatformNVGPUUserProperties.inc"

enum {
#define LLDB_PROPERTIES_platformnvgpuuser
#include "PlatformNVGPUUserPropertiesEnum.inc"
};
} // namespace

PlatformNVGPU::PluginProperties::PluginProperties() {
  m_collection_sp = std::make_shared<OptionValueProperties>(
      PlatformNVGPU::GetPluginNameStatic(/*is_host=*/false));
  m_collection_sp->Initialize(g_platformnvgpuuser_properties);
}

FileSpec PlatformNVGPU::PluginProperties::GetNvdisasmPath() {
  return GetPropertyAtIndexAs<FileSpec>(ePropertyNvdisasmPath, {});
}

PlatformNVGPU::PluginProperties &PlatformNVGPU::GetGlobalProperties() {
  static PluginProperties g_settings;
  return g_settings;
}

static uint32_t g_initialize_count = 0;

PlatformSP PlatformNVGPU::CreateInstance(bool force, const ArchSpec *arch) {
  bool create = force;
  if (!create && arch)
    create = arch->GetTriple().isNVPTX();
  if (create)
    return PlatformSP(new PlatformNVGPU());
  return PlatformSP();
}

llvm::StringRef PlatformNVGPU::GetPluginDescriptionStatic(bool is_host) {
  return "NVGPU platform plug-in.";
}

void PlatformNVGPU::Initialize() {
  Platform::Initialize();

  if (g_initialize_count++ == 0) {
    PluginManager::RegisterPlugin(
        PlatformNVGPU::GetPluginNameStatic(false),
        PlatformNVGPU::GetPluginDescriptionStatic(false),
        PlatformNVGPU::CreateInstance, PlatformNVGPU::DebuggerInitialize);
  }
}

void PlatformNVGPU::DebuggerInitialize(Debugger &debugger) {
  if (!PluginManager::GetSettingForPlatformPlugin(
          debugger, GetPluginNameStatic(/*is_host=*/false))) {
    PluginManager::CreateSettingForPlatformPlugin(
        debugger, GetGlobalProperties().GetValueProperties(),
        "Properties for the NVGPU platform plugin.",
        /*is_global_property=*/true);
  }
}

void PlatformNVGPU::Terminate() {
  if (g_initialize_count > 0)
    if (--g_initialize_count == 0)
      PluginManager::UnregisterPlugin(PlatformNVGPU::CreateInstance);

  Platform::Terminate();
}

PlatformNVGPU::PlatformNVGPU() : Platform(/*is_host=*/false) {
  m_supported_architectures =
      CreateArchList({llvm::Triple::nvptx64}, llvm::Triple::CUDA);
}

std::vector<ArchSpec>
PlatformNVGPU::GetSupportedArchitectures(const ArchSpec &process_host_arch) {
  return m_supported_architectures;
}

void PlatformNVGPU::GetStatus(Stream &strm) { Platform::GetStatus(strm); }

void PlatformNVGPU::CalculateTrapHandlerSymbolNames() {}

lldb::UnwindPlanSP
PlatformNVGPU::GetTrapHandlerUnwindPlan(const llvm::Triple &triple,
                                        ConstString name) {
  return {};
}

CompilerType PlatformNVGPU::GetSiginfoType(const llvm::Triple &triple) {
  return CompilerType();
}

lldb::ProcessSP PlatformNVGPU::Attach(ProcessAttachInfo &attach_info,
                                      Debugger &debugger, Target *target,
                                      Status &error) {
  error = Status::FromErrorString("PlatformNVGPU::Attach() not implemented");
  return lldb::ProcessSP();
}

llvm::Error PlatformNVGPU::LocationToValue(RegisterContext *reg_ctx,
                                           lldb::RegisterKind reg_kind,
                                           uint32_t location, Value &value) {
  TargetSP target_sp = reg_ctx->CalculateTarget();
  if (!target_sp)
    return llvm::createStringError("missing register context");

  size_t length = sizeof(uint32_t);
  value.SetValueType(Value::ValueType::Scalar);

  uint32_t offset = location & 0x00FFFFFF;
  uint32_t location_class = location >> 24;
  switch (location_class) {
  case REG_CLASS_REG_PRED:
  case REG_CLASS_REG_FULL:
  case REG_CLASS_REG_HALF:
  case REG_CLASS_UREG_PRED:
  case REG_CLASS_UREG_FULL:
  case REG_CLASS_UREG_HALF: {
    bool half = false;
    if (location_class == REG_CLASS_REG_HALF) {
      location = REG_CLASS_REG_FULL << 24 | offset;
      half = true;
    } else if (location_class == REG_CLASS_UREG_HALF) {
      location = REG_CLASS_UREG_FULL << 24 | offset;
      half = true;
    }

    RegisterValue reg_value;
    llvm::Error error = reg_ctx->ReadRegister(reg_kind, location, reg_value);

    if (error)
      return error;

    if (!reg_value.GetScalarValue(value.GetScalar())) {
      return llvm::createStringError(
          llvm::inconvertibleErrorCode(),
          "failed to get scalar value from register");
    }

    if (half) {
      if (value.GetScalar().ExtractBitfield(length * 8, 0)) {
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "register bitfield extraction failed");
      }
    } else {
      const RegisterInfo *reg_info =
          reg_ctx->GetRegisterInfo(reg_kind, location);
      if (reg_info)
        value.SetContext(Value::ContextType::RegisterInfo,
                         const_cast<RegisterInfo *>(reg_info));
    }
    break;
  }
  case REG_CLASS_LMEM_REG_OFFSET:
  case REG_CLASS_MEM_LOCAL: {
    lldb::addr_t value_addr = offset;

    if (location_class == REG_CLASS_LMEM_REG_OFFSET) {
      lldb::StackFrameSP frame_sp = reg_ctx->CalculateStackFrame();
      if (!frame_sp) {
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                       "failed to calculate stack frame");
      }
      value_addr =
          frame_sp->GetStackID().GetCallFrameAddressWithoutMetadata() + offset;
    }

    ThreadSP thread_sp = reg_ctx->GetThread().shared_from_this();
    ProcessSP process_sp(thread_sp->GetProcess());

    if (ABI *abi = process_sp->GetABI().get()) {
      ExecutionContext exe_ctx;
      reg_ctx->CalculateExecutionContext(exe_ctx);
      value = Scalar(value_addr);
      value.SetValueType(Value::ValueType::LoadAddress);
      value.SetAddressSpace(abi->GetDefaultStackAddressSpace(), &exe_ctx);
    }
    break;
  }
  case REG_CLASS_INVALID: {
    value.ResizeData(length);
    // Note that "0" is not a correct value for the unknown bits.
    // It would be better to also return a mask of valid bits together
    // with the expression result, so the debugger can print missing
    // members as "<optimized out>" or something.
    ::memset(value.GetBuffer().GetBytes(), 0, length);
    break;
  }
  }

  return llvm::Error::success();
}

std::optional<llvm::Error>
PlatformNVGPU::ReadVirtualRegister(RegisterContext *reg_ctx,
                                   lldb::RegisterKind reg_kind,
                                   lldb::regnum64_t reg_num, Value &value) {
  Log *log = GetLog(LLDBLog::Modules);
  LLDB_LOG(log, "ReadVirtualRegister: reg_kind={0}, reg_num={1}", reg_kind,
           reg_num);
  lldb::StackFrameSP frame_sp = reg_ctx->CalculateStackFrame();
  if (!frame_sp)
    return llvm::createStringError("failed to calculate stack frame");
  const Address &pc = frame_sp->GetFrameCodeAddress();
  uint64_t locations =
      FindRegisterLocations(pc.GetModule(), pc.GetFileAddress(), reg_num);
  if (locations == 0) {
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "register location not found");
  }

  Value low_half_value;
  llvm::Error error = LocationToValue(reg_ctx, reg_kind, locations & 0xFFFFFFFF,
                                      low_half_value);

  if (error)
    return std::move(error);

  // If there is more than one location, we need to form a composite
  uint32_t top_location = locations >> 32;
  if (top_location == 0) {
    value = std::move(low_half_value);
    return llvm::Error::success();
  }

  value.AppendDataToHostBuffer(low_half_value);
  Value hi_half_value;
  error = LocationToValue(reg_ctx, reg_kind, top_location, hi_half_value);

  if (error)
    return std::move(error);

  value.AppendDataToHostBuffer(hi_half_value);
  return llvm::Error::success();
}

// nvcc compiles the launch of each kernel into host functions. The first has
// the kernel's name and parameters, so a breakpoint on the kernel's name
// resolves in it as well as in the kernel. nvcc attributes its code to the
// kernel's first and last lines, so a breakpoint on a line of the kernel's
// body that has no host code moves to the last one. All the function does is
// call the launch stub, named "__device_stub_" followed by the kernel's
// mangled name, for example "__device_stub__Z6kerneli(int)" for
// "void kernel(int)". The stub's name mangles the kernel's name as if the
// kernel had external C++ linkage, so it can differ from the first function's
// linkage name: a static kernel's has an "L" (_ZL6kerneli), and an extern "C"
// kernel's is not mangled (kernel). A template kernel has a second stub,
// named "__wrapper__device_stub_" followed by the kernel's name, between the
// two. An optimizing host compiler can inline the stubs and drop their
// symbols.
//
// Finding the stub for a function at a breakpoint location costs a few name
// lookups, so the locations are checked one at a time as they are made, and
// no module is searched for every stub up front.
static constexpr llvm::StringLiteral g_launch_stub_prefix = "__device_stub_";

/// Whether \a name names one of nvcc's launch stubs.
static bool IsLaunchStub(const Mangled &name) {
  return name.GetName(Mangled::ePreferMangled)
      .GetStringRef()
      .contains(g_launch_stub_prefix);
}

/// \a name's C++ linkage name, or an empty string if it has none. For a
/// function whose debug information has no linkage name, lldb keeps the
/// function's plain name in place of the mangled one.
static llvm::StringRef GetCxxLinkageName(const Mangled &name) {
  llvm::StringRef linkage_name = name.GetMangledName().GetStringRef();
  return linkage_name.starts_with("_Z") ? linkage_name : llvm::StringRef();
}

/// The mangled kernel name in \a stub_name, the name of a launch stub, or an
/// empty string if it does not have one. \a stub_name can have the stub's
/// scope and parameters, as a demangled name does.
static llvm::StringRef GetStubKernelName(llvm::StringRef stub_name) {
  stub_name = stub_name.take_until([](char c) { return c == '('; });
  size_t scope_end = stub_name.rfind("::");
  if (scope_end != llvm::StringRef::npos)
    stub_name = stub_name.drop_front(scope_end + 2);
  if (!stub_name.consume_front(g_launch_stub_prefix) ||
      !stub_name.starts_with("_Z"))
    return {};
  return stub_name;
}

/// \a name's function name without its scope or parameters.
static llvm::StringRef GetUnqualifiedName(const Mangled &name) {
  // A name that is not mangled keeps its parameters, as in "::kernel(int)",
  // which lldb makes up for a function whose debug information has no
  // linkage name.
  llvm::StringRef unqualified =
      name.GetName(Mangled::ePreferDemangledWithoutArguments).GetStringRef();
  if (unqualified.ends_with(")")) {
    int depth = 0;
    for (size_t i = unqualified.size(); i > 0; --i) {
      if (unqualified[i - 1] == ')') {
        ++depth;
      } else if (unqualified[i - 1] == '(' && --depth == 0) {
        unqualified = unqualified.take_front(i - 1);
        break;
      }
    }
  }
  size_t scope_end = unqualified.rfind("::");
  if (scope_end != llvm::StringRef::npos)
    unqualified = unqualified.drop_front(scope_end + 2);
  return unqualified;
}

/// Whether \a kernel_name, the mangled kernel name in a launch stub's name, is
/// the kernel of \a function, a host function.
static bool IsKernelOf(llvm::StringRef kernel_name, const Mangled &function) {
  Mangled kernel(kernel_name);
  llvm::StringRef linkage_name = GetCxxLinkageName(function);
  if (!linkage_name.empty()) {
    // Demangling drops the difference a static kernel makes.
    return linkage_name == kernel_name ||
           kernel.GetDemangledName() == function.GetDemangledName();
  }
  // Without a linkage name, compare the names alone, as for the function of
  // an extern "C" kernel, whose name C linkage keeps from being overloaded.
  return GetUnqualifiedName(kernel) == GetUnqualifiedName(function);
}

/// A name without parameters that the launch stub of a kernel would have.
struct LaunchStubName {
  std::string name;
  /// Whether the name of the kernel's host function marks it as having
  /// internal linkage, which the stub's name drops.
  bool internal;
};

/// The names that the launch stub of a kernel would have, if \a linkage_name
/// is the linkage name of the kernel's host function.
static llvm::SmallVector<LaunchStubName, 2>
GetLaunchStubNames(llvm::StringRef linkage_name) {
  llvm::SmallVector<LaunchStubName, 2> names;
  if (!linkage_name.starts_with("_Z"))
    return names;
  names.push_back({(g_launch_stub_prefix + linkage_name).str(), false});
  // A static kernel's name has an "L" before an unqualified name for its
  // internal linkage, which the stub's name drops.
  for (size_t i = 2; i + 1 < linkage_name.size(); ++i)
    if (linkage_name[i] == 'L' && llvm::isDigit(linkage_name[i + 1]))
      names.push_back({(g_launch_stub_prefix + linkage_name.take_front(i) +
                        linkage_name.drop_front(i + 1))
                           .str(),
                       true});
  return names;
}

/// Whether \a block, or a block inlined in it, is an inlined launch stub of
/// the kernel of \a function.
static bool HasInlinedLaunchStub(const Block &block, const Mangled &function) {
  for (Block *child = block.GetFirstChild(); child;
       child = child->GetSibling()) {
    if (const InlineFunctionInfo *info = child->GetInlinedFunctionInfo()) {
      llvm::StringRef kernel_name =
          GetStubKernelName(info->GetName().GetStringRef());
      if (!kernel_name.empty() && IsKernelOf(kernel_name, function))
        return true;
    }
    if (HasInlinedLaunchStub(*child, function))
      return true;
  }
  return false;
}

/// Whether \a stub, a launch stub's symbol found under \a name, is the stub
/// that \a sc's function calls. Another compile unit can have a stub with the
/// name: that of a kernel with the function's name and parameters, if one of
/// the two has internal linkage.
static bool IsStubOf(const Symbol &stub, const LaunchStubName &name,
                     const SymbolContext &sc) {
  // The stub of a kernel whose host function's name marks internal linkage
  // has internal linkage too, which an external kernel's stub does not. A
  // stub with internal linkage can belong to a host function whose name does
  // not show it: nvcc gives the stubs of all template kernels internal
  // linkage.
  llvm::StringRef stub_linkage_name =
      stub.GetMangled().GetMangledName().GetStringRef();
  if (name.internal && stub_linkage_name.starts_with("_Z") &&
      !stub_linkage_name.starts_with("_ZL"))
    return false;
  // The function's compile unit has the stubs of all the kernels it defines.
  // Without debug information, nothing tells which compile unit a symbol is
  // in.
  if (!sc.comp_unit)
    return true;
  return stub.ValueIsAddress() &&
         stub.GetAddressRef().CalculateSymbolContextCompileUnit() ==
             sc.comp_unit;
}

/// If \a addr is in a host function that nvcc generated to launch a kernel,
/// rather than in a launch stub, return that function's name.
static std::optional<Mangled> FindKernelLaunchFunction(const Address &addr) {
  SymbolContext sc;
  addr.CalculateSymbolContext(&sc,
                              eSymbolContextModule | eSymbolContextCompUnit |
                                  eSymbolContextFunction | eSymbolContextBlock |
                                  eSymbolContextSymbol);
  if (!sc.module_sp)
    return std::nullopt;

  // The functions at the address, innermost first. With optimization, the
  // launch stubs are inlined in the function that launches the kernel, which
  // can be inlined in turn, and the stubs inline code of their own.
  struct Frame {
    Mangled name;
    const Block *block;
  };
  llvm::SmallVector<Frame, 4> frames;
  for (Block *block = sc.block ? sc.block->GetContainingInlinedBlock()
                               : nullptr;
       block; block = block->GetInlinedParent()) {
    const InlineFunctionInfo *info = block->GetInlinedFunctionInfo();
    frames.push_back(
        {info->GetMangled() ? info->GetMangled() : Mangled(info->GetName()),
         block});
  }
  if (sc.function) {
    // The debug information can leave out the linkage name that the symbol
    // has, as GCC's does for a function with internal linkage.
    Mangled name = sc.function->GetMangled();
    if (GetCxxLinkageName(name).empty() && sc.symbol &&
        !GetCxxLinkageName(sc.symbol->GetMangled()).empty())
      name = sc.symbol->GetMangled();
    frames.push_back({name, &sc.function->GetBlock(true)});
  } else if (sc.symbol) {
    frames.push_back({sc.symbol->GetMangled(), nullptr});
  }

  // The function that launches a kernel is the one that encloses its
  // outermost launch stub. A location in a stub itself, such as one of a
  // breakpoint on a stub's name, is not one of a breakpoint in a kernel.
  size_t index = 0;
  for (size_t i = frames.size(); i > 0; --i) {
    if (IsLaunchStub(frames[i - 1].name)) {
      index = i;
      break;
    }
  }
  if (index == frames.size())
    return std::nullopt;
  const Frame &frame = frames[index];

  llvm::StringRef linkage_name = GetCxxLinkageName(frame.name);
  for (const LaunchStubName &stub_name : GetLaunchStubNames(linkage_name)) {
    SymbolContextList stubs;
    sc.module_sp->FindFunctionSymbols(ConstString(stub_name.name),
                                      eFunctionNameTypeBase, stubs);
    for (const SymbolContext &stub_sc : stubs)
      if (stub_sc.symbol && IsStubOf(*stub_sc.symbol, stub_name, sc))
        return frame.name;
  }

  if (frame.block && HasInlinedLaunchStub(*frame.block, frame.name))
    return frame.name;

  // The stub of an extern "C" kernel has a name that the function's name
  // cannot spell, so look for it among the functions of the function's
  // compile unit, which has the stubs of all the kernels it defines.
  if (linkage_name.empty() && sc.comp_unit &&
      Language::LanguageIsCPlusPlus(sc.comp_unit->GetLanguage()) &&
      sc.comp_unit->FindFunction([&](const FunctionSP &function_sp) {
        llvm::StringRef kernel_name = GetStubKernelName(
            function_sp->GetMangled().GetName(Mangled::ePreferDemangled));
        return !kernel_name.empty() && IsKernelOf(kernel_name, frame.name);
      }))
    return frame.name;

  return std::nullopt;
}

/// Whether the GPU target can resolve \a bp, a breakpoint of the native
/// target, the way the native target does: by a function name, a source line
/// or a source pattern, in any module. A breakpoint on an address, or limited
/// to some modules, is in the host code the user chose.
static bool CanResolveInKernels(Breakpoint &bp) {
  BreakpointResolverSP resolver_sp = bp.GetResolver();
  if (!resolver_sp)
    return false;
  const BreakpointResolver::ResolverTy resolver_type =
      resolver_sp->GetResolverTy();
  if (resolver_type != BreakpointResolver::FileLineResolver &&
      resolver_type != BreakpointResolver::NameResolver &&
      resolver_type != BreakpointResolver::FileRegexResolver)
    return false;
  SearchFilterSP filter_sp = bp.GetSearchFilter();
  if (!filter_sp)
    return true;
  const SearchFilter::FilterTy filter_type = filter_sp->GetFilterTy();
  return filter_type != SearchFilter::ByModule &&
         filter_type != SearchFilter::ByModules;
}

void PlatformNVGPU::HandleNativeBreakpointLocation(BreakpointLocation &bp_loc) {
  Breakpoint &bp = bp_loc.GetBreakpoint();
  if (!CanResolveInKernels(bp))
    return;
  std::optional<Mangled> function =
      FindKernelLaunchFunction(bp_loc.GetAddress());
  if (!function)
    return;

  // Disable the location rather than remove it, so that the user can enable
  // it to stop where the CPU launches the kernel.
  Log *log = GetLog(LLDBLog::Breakpoints);
  LLDB_LOG(log,
           "disabling breakpoint location {0}.{1} in {2}, which only launches "
           "a kernel",
           bp.GetID(), bp_loc.GetID(), function->GetName());
  if (llvm::Error error = bp_loc.SetEnabled(false))
    LLDB_LOG_ERROR(log, std::move(error),
                   "while disabling the breakpoint location: {0}");
}

///   The PTX to SASS register map table is made of a series of entries,
///   one per function. Each function entry is made of a list of register
///   mappings, from a PTX register to a SASS register. The table size is
///   saved in the first 32 bits.
///
///   | fct name | number of entries |
///   | idx | ptx_reg | sass_reg | start | end |
///   | idx | ptx_reg | sass_reg | start | end |
///   ...
///   | idx | ptx_reg | sass_reg | start | end |
///   | fct name | number of entries |
///   | idx | ptx_reg | sass_reg | start | end |
///   ...
///   ...
///
///   A PTX reg is mapped to one more SASS registers. If a PTX register
///   is mapped to more than one SASS register, multiple entries are
///   required and the 'idx' field is incremented by 1 for each one of
///   them. The 'start' and 'end' addresses indicate the physical address
///   between which the mapping is valid.
///
///   The 8 high bits of a sass_reg are the register class (see cudadebugger.h).
///   The low 24 bits are either the register index, or the offset in local
///   memory, or the stack pointer register index and the offset.
///
void PlatformNVGPU::ParseRegisterMap(const lldb::ModuleSP &module_sp,
                                     PTXModuleRegMap &functions) {
  Log *log = GetLog(LLDBLog::Modules);
  std::string module_name = module_sp->GetSpecificationDescription();

  ObjectFile *obj_file = module_sp->GetObjectFile();
  if (!obj_file) {
    LLDB_LOG(log, "ParseRegisterMap: no object file for module {0}",
             module_name);
    return;
  }

  SectionList *sections = obj_file->GetSectionList();
  if (!sections) {
    LLDB_LOG(log, "ParseRegisterMap: no section list for module {0}",
             module_name);
    return;
  }
  // Find .nv_debug_info_reg_sass section
  ConstString section_name(".nv_debug_info_reg_sass");
  SectionSP section_sp = sections->FindSectionByName(section_name);
  if (!section_sp) {
    LLDB_LOG(log,
             "ParseRegisterMap: .nv_debug_info_reg_sass section not "
             "found in module {0}",
             module_name);
    return;
  }

  // Read section data
  DataExtractor data;
  if (!obj_file->ReadSectionData(section_sp.get(), data)) {
    LLDB_LOG(log,
             "ParseRegisterMap: failed to read section data from module {0}",
             module_name);
    return;
  }

  // The section holds one block of entries per function.
  lldb::offset_t offset = 0;
  while (data.ValidOffset(offset)) {
    lldb::offset_t block_offset = offset;
    if (!RecordFunctionRegisterMap(module_sp, data, offset, functions)) {
      LLDB_LOG(log,
               "ParseRegisterMap: failed to read the function block at offset "
               "{0:x} in module {1}",
               block_offset, module_name);
      return;
    }
  }
}

/// Add the entries of the function block that starts at `offset` in `data` to
/// the function's map in `functions`, and move `offset` past the block. Return
/// false if the data is malformed or ends inside the block.
bool PlatformNVGPU::RecordFunctionRegisterMap(const lldb::ModuleSP &module_sp,
                                              const DataExtractor &data,
                                              lldb::offset_t &offset,
                                              PTXModuleRegMap &functions) {
  Log *log = GetLog(LLDBLog::Modules);

  // Read header
  if (!data.ValidOffsetForDataOfSize(offset, 8)) {
    LLDB_LOG(log, "ParseRegisterMap: section too small for header");
    return false;
  }

  const char *function_name = data.GetCStr(&offset);
  if (!function_name) {
    LLDB_LOG(log, "ParseRegisterMap: truncated function name");
    return false;
  }
  uint32_t num_entries = data.GetU32(&offset);

  LLDB_LOG(log, "ParseRegisterMap: function={0}, num_entries={1}",
           function_name, num_entries);

  // Find the function's file address range from its symbol, by its whole
  // name: one function's name can contain another's. Looking it up in the
  // symbol table does not need the DWARF name index.
  lldb::addr_t func_start = 0;
  lldb::addr_t func_end = 0;
  const Symbol *symbol = nullptr;
  if (Symtab *symtab = module_sp->GetSymtab())
    symbol = symtab->FindFirstSymbolWithNameAndType(
        ConstString(function_name), eSymbolTypeCode, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  // Each function has a map of its own, so that a register's list holds only
  // that function's ranges.
  PTXPRegMap *function_map = nullptr;
  if (symbol && symbol->ValueIsAddress()) {
    func_start = symbol->GetFileAddress();
    func_end = func_start + symbol->GetByteSize();
    function_map = &functions[func_start];
    LLDB_LOG(log, "Function {0}: [{1:x} - {2:x})", function_name, func_start,
             func_end);
  } else {
    // Still read past the function's entries to reach the next block.
    LLDB_LOG(log, "Function {0} symbol not found.", function_name);
  }

  // Parse each entry, but we don't support overlapping code ranges for
  // the same PTX register with the same index. If such cases are found,
  // the last entrywill overwrite the previous one.
  for (uint32_t i = 0; i < num_entries; ++i) {
    // Read PTX location index
    if (!data.ValidOffsetForDataOfSize(offset, 4)) {
      LLDB_LOG(log, "ParseRegisterMap: truncated entry {0} index", i);
      return false;
    }

    uint32_t idx = data.GetU32(&offset);
    // We only support up to 64-bit PTX registers
    if (idx > 1) {
      LLDB_LOG(log, "ParseRegisterMap: malformed entry {0} with index {1}", i,
               idx);
      return false;
    }

    const char *reg_name_cstr = data.GetCStr(&offset);
    if (!reg_name_cstr) {
      LLDB_LOG(log, "ParseRegisterMap: truncated entry {0} register name", i);
      return false;
    }
    std::string reg_name = reg_name_cstr;

    if (reg_name.size() > sizeof(uint64_t)) {
      LLDB_LOG(log, "ParseRegisterMap: at entry {0} register name {1} too long",
               i, idx);

      data.GetU32(&offset);
      data.GetU32(&offset);
      data.GetU32(&offset);
      continue;
    }

    // Get register ID from reg_name and skipp the '\0' at the end
    uint64_t reg_num = 0;
    for (uint32_t j = 0; j < reg_name.size(); j++) {
      reg_num <<= 8;
      reg_num |= reg_name[j];
    }

    if (!data.ValidOffsetForDataOfSize(offset, 4)) {
      LLDB_LOG(log,
               "ParseRegisterMap: truncated entry {0} location at index {1}", i,
               idx);
      return false;
    }

    uint32_t location = data.GetU32(&offset);

    // Read PC range
    if (!data.ValidOffsetForDataOfSize(offset, 8)) {
      LLDB_LOG(log, "ParseRegisterMap: truncated entry {0} PC range", i);
      return false;
    }

    lldb::addr_t pc_start = func_start + data.GetU32(&offset);
    lldb::addr_t pc_end = func_start + data.GetU32(&offset);
    lldb::addr_t pc_extended_end = func_end;
    if (!function_map)
      continue;
    PTXPRegMap &ptx_reg_map = *function_map;

    auto map_iter = ptx_reg_map.find(reg_num);
    if (map_iter == ptx_reg_map.end()) {
      PTXPieceToSassEntry entry;
      entry.pc_start = pc_start;
      entry.pc_end = pc_end;
      entry.pc_extended_end = pc_extended_end;
      entry.reg_name = reg_name;
      entry.locations |= ((uint64_t)location) << (idx * 32);
      ptx_reg_map[reg_num].push_back(entry);
      continue;
    }

    std::list<PTXPieceToSassEntry>::iterator iter = map_iter->second.begin();
    std::list<PTXPieceToSassEntry>::iterator prev = map_iter->second.end();

    for (; iter != map_iter->second.end(); prev = iter, iter++) {
      // The list is ordered from low address to high, so this is not the
      // correct place.
      if (pc_start >= iter->pc_end)
        continue;

      // New entry has some overlap with the current range, so we need to
      // split the existing range and insert a new entry.
      if (pc_start > iter->pc_start) {
        PTXPieceToSassEntry entry;
        entry.pc_start = iter->pc_start;
        entry.pc_end = pc_start;
        entry.pc_extended_end = pc_start;
        entry.reg_name = reg_name;
        entry.locations = iter->locations;
        iter->pc_start = pc_start;
        iter = ptx_reg_map[reg_num].insert(iter, entry);
        continue;
      }

      // We found the same range start but the the end could still
      // be different.
      if (pc_start == iter->pc_start) {
        // If the end of the range is the same, then just update the existing
        // location. This is valid because we don't support PTX embeded
        // overalpping locations.
        if (pc_end == iter->pc_end) {
          iter->locations |= ((uint64_t)location) << (idx * 32);
          break;
        }
        // If the end of the new range is later, split the range into two
        // ranges.
        if (pc_end > iter->pc_end) {
          iter->locations |= ((uint64_t)location) << (idx * 32);
          pc_start = iter->pc_end;
          continue;
        }

        // If the new range is shorter, update the current range and insert
        // new element before it.
        PTXPieceToSassEntry entry = (*iter);
        iter->pc_start = pc_end;
        entry.pc_end = pc_end;
        entry.pc_extended_end = pc_end;
        entry.reg_name = reg_name;
        entry.locations |= ((uint64_t)location) << (idx * 32);
        map_iter->second.insert(iter, entry);
        break;
        // New range start comes before the current range start.
      }

      // New range comes before the current range in the list, but might
      // overlap with it.
      PTXPieceToSassEntry entry;
      entry.pc_start = pc_start;
      entry.pc_end = pc_end;
      entry.reg_name = reg_name;
      entry.locations |= ((uint64_t)location) << (idx * 32);
      entry.pc_extended_end = pc_extended_end;

      // Check if the next range belong to the same function.
      if (func_start <= iter->pc_start && func_end >= iter->pc_end) {
        entry.pc_extended_end = iter->pc_start;
      }

      // Correct extended range of the previous element.
      if (prev != map_iter->second.end() && func_start <= prev->pc_start &&
          func_end > prev->pc_end) {
        prev->pc_extended_end = pc_start;
      }

      // Need to split the range and continue.
      if (pc_end > iter->pc_start) {
        entry.pc_end = iter->pc_start;
        pc_start = iter->pc_start;
        iter = map_iter->second.insert(iter, entry);
        continue;
      }

      // No overlap, so we can insert the new range at the current position.
      map_iter->second.insert(iter, entry);
      break;
    }

    // New range needs to be inserted at the end of the list.
    if (iter == map_iter->second.end()) {
      PTXPieceToSassEntry entry;
      entry.pc_start = pc_start;
      entry.pc_end = pc_end;
      entry.pc_extended_end = pc_extended_end;
      entry.reg_name = reg_name;
      entry.locations |= ((uint64_t)location) << (idx * 32);
      map_iter->second.push_back(entry);
    }
  }

  return true;
}

/// Return the register maps of the functions of `module_sp`, which are read
/// from the module the first time they are needed. A module without them gets
/// an empty map. The caller holds m_entries_mutex.
const PTXModuleRegMap &
PlatformNVGPU::GetRegisterMap(const lldb::ModuleSP &module_sp) {
  auto [iter, inserted] = m_entries.try_emplace(module_sp);
  if (inserted)
    ParseRegisterMap(module_sp, iter->second);
  return iter->second;
}

uint64_t PlatformNVGPU::FindRegisterLocations(const lldb::ModuleSP &module_sp,
                                              lldb::addr_t file_addr,
                                              uint64_t reg_num) {
  if (!module_sp)
    return 0;

  Log *log = GetLog(LLDBLog::Modules);
  std::lock_guard<std::mutex> guard(m_entries_mutex);
  const PTXModuleRegMap &functions = GetRegisterMap(module_sp);
  // The function that holds `file_addr` is the last one to start at or before
  // it. An address past that function's end matches none of its entries.
  auto function_iter = functions.upper_bound(file_addr);
  if (function_iter == functions.begin()) {
    LLDB_LOG(log,
             "FindRegisterLocations: no PTX register map for {0:x} in the "
             "module {1}",
             file_addr, module_sp->GetSpecificationDescription());
    return 0;
  }
  const PTXPRegMap &ptx_reg_map = std::prev(function_iter)->second;
  auto map_iter = ptx_reg_map.find(reg_num);
  if (map_iter == ptx_reg_map.end()) {
    LLDB_LOG(log,
             "FindRegisterLocations: PTX register mapping not found in the "
             "module {0}",
             module_sp->GetSpecificationDescription());
    return 0;
  }

  for (const PTXPieceToSassEntry &entry : map_iter->second) {
    if (file_addr >= entry.pc_start && file_addr < entry.pc_end)
      return entry.locations;
  }

  LLDB_LOG(log, "FindRegisterLocations: PTX register location not found");
  return 0;
}

namespace {
/// Reads the registers that hold a GPU thread's CUDA coordinates and the fault
/// address of its warp. When the GPU stops, lldb-server sends threadIdx and
/// blockIdx for every thread, and errorPC for a thread whose exception has
/// one, so reading them sends no packet. A core file records them in its lane,
/// CTA and warp rows. A register that a thread does not have is unavailable,
/// except errorPC, which reads 0 when the thread's warp has no fault address.
class CUDARegisterReader {
public:
  std::optional<nvgpu::Dim3u> ReadThreadIdx(RegisterContext &reg_ctx) const {
    return ReadDim3(reg_ctx, GetRegisterInfos(reg_ctx).thread_idx);
  }

  std::optional<nvgpu::Dim3u> ReadBlockIdx(RegisterContext &reg_ctx) const {
    return ReadDim3(reg_ctx, GetRegisterInfos(reg_ctx).block_idx);
  }

  /// \return
  ///     The errorPC of the thread's warp, or LLDB_INVALID_ADDRESS when it has
  ///     none.
  lldb::addr_t ReadErrorPC(RegisterContext &reg_ctx) const;

private:
  struct RegisterInfos {
    const RegisterInfo *thread_idx;
    const RegisterInfo *block_idx;
    const RegisterInfo *error_pc;
  };

  /// Every thread of a process has the same register layout, so the registers
  /// are looked up by name once, in the first register context read.
  const RegisterInfos &GetRegisterInfos(RegisterContext &reg_ctx) const;

  /// Read a CUDA uint3 register, or return std::nullopt when it is
  /// unavailable.
  static std::optional<nvgpu::Dim3u> ReadDim3(RegisterContext &reg_ctx,
                                              const RegisterInfo *reg_info);

  mutable std::optional<RegisterInfos> m_reg_infos;
};
} // namespace

const CUDARegisterReader::RegisterInfos &
CUDARegisterReader::GetRegisterInfos(RegisterContext &reg_ctx) const {
  if (!m_reg_infos)
    m_reg_infos = RegisterInfos{reg_ctx.GetRegisterInfoByName("threadIdx"),
                                reg_ctx.GetRegisterInfoByName("blockIdx"),
                                reg_ctx.GetRegisterInfoByName("errorPC")};
  return *m_reg_infos;
}

std::optional<nvgpu::Dim3u>
CUDARegisterReader::ReadDim3(RegisterContext &reg_ctx,
                             const RegisterInfo *reg_info) {
  RegisterValue value;
  if (!reg_info || !reg_ctx.ReadRegister(reg_info, value) ||
      value.GetByteSize() != 3 * sizeof(uint32_t))
    return std::nullopt;
  DataExtractor data(value.GetBytes(), value.GetByteSize(),
                     value.GetByteOrder(), sizeof(uint32_t));
  lldb::offset_t offset = 0;
  nvgpu::Dim3u dim;
  dim.x = data.GetU32(&offset);
  dim.y = data.GetU32(&offset);
  dim.z = data.GetU32(&offset);
  return dim;
}

lldb::addr_t CUDARegisterReader::ReadErrorPC(RegisterContext &reg_ctx) const {
  const RegisterInfo *reg_info = GetRegisterInfos(reg_ctx).error_pc;
  RegisterValue value;
  if (!reg_info || !reg_ctx.ReadRegister(reg_info, value))
    return LLDB_INVALID_ADDRESS;
  // A warp without a valid errorPC reads 0, live and in a core file.
  const lldb::addr_t error_pc = value.GetAsUInt64(/*fail_value=*/0);
  return error_pc == 0 ? LLDB_INVALID_ADDRESS : error_pc;
}

/// Per-dimension value tracker for the aggregated thread-list path.
///
/// Stores every distinct value seen for a single CUDA coordinate dimension
/// (e.g. blockIdx.x) within a group, so we can decide between three display
/// forms: a single value, a contiguous range, or a wildcard when the values
/// are non-contiguous.
struct DimSet {
  uint32_t min_v = std::numeric_limits<uint32_t>::max();
  uint32_t max_v = std::numeric_limits<uint32_t>::min();
  // DenseSet<uint32_t> reserves UINT32_MAX and UINT32_MAX - 1 as sentinels.
  // Widening the storage preserves every valid uint32_t coordinate.
  llvm::DenseSet<uint64_t> values;

  void Insert(uint32_t v) {
    min_v = std::min(min_v, v);
    max_v = std::max(max_v, v);
    values.insert(v);
  }
  bool IsEmpty() const { return values.empty(); }
  bool IsSingle() const { return values.size() == 1; }
  bool IsContiguous() const {
    return !IsEmpty() && static_cast<uint64_t>(max_v) - min_v + 1 ==
                             static_cast<uint64_t>(values.size());
  }
};

/// How a group's representative location was identified.
///
/// Resolution order: LineAndFunction first (most specific), then FunctionOnly
/// (e.g. function missing line info), then PCOnly (no symbol resolution at
/// all). Each tier produces a distinct group key and a distinct rendering.
/// FilteredOut is a synthetic tier used to collapse all threads dropped by a
/// list-time filter (e.g. --exceptions) into a single summary entry that is
/// rendered alongside the real groups.
///
/// Empty and Tombstone are sentinels reserved for llvm::DenseMapInfo<GroupKey>
/// and are never produced by BuildGroupKey.
enum class GroupKind {
  LineAndFunction,
  FunctionOnly,
  PCOnly,
  FilteredOut,
  Empty,
  Tombstone,
};

/// Identity of an aggregated thread group. Only fields relevant to the kind
/// are populated; the rest stay defaulted and are ignored by equality and
/// hashing (e.g. `pc` is meaningful only for PCOnly groups).
struct GroupKey {
  GroupKind kind = GroupKind::PCOnly;
  std::string file;
  uint32_t line = 0;
  std::string function;
  lldb::addr_t pc = LLDB_INVALID_ADDRESS;
  lldb::StopReason stop_reason = lldb::eStopReasonInvalid;
  uint64_t stop_value = 0;
  /// False unless both block and thread coordinates are available. Part of
  /// the identity so a thread without them never shares a row with threads
  /// that have them at the same location.
  bool has_coord = true;

  bool operator==(const GroupKey &other) const {
    if (kind != other.kind)
      return false;
    // Sentinel-like kinds (FilteredOut, plus DenseMap Empty/Tombstone)
    // carry no additional identity beyond the kind itself.
    if (kind == GroupKind::FilteredOut || kind == GroupKind::Empty ||
        kind == GroupKind::Tombstone)
      return true;
    if (stop_reason != other.stop_reason || stop_value != other.stop_value)
      return false;
    if (has_coord != other.has_coord)
      return false;
    switch (kind) {
    case GroupKind::LineAndFunction:
      return line == other.line && file == other.file &&
             function == other.function;
    case GroupKind::FunctionOnly:
      return function == other.function;
    case GroupKind::PCOnly:
      return pc == other.pc;
    case GroupKind::FilteredOut:
    case GroupKind::Empty:
    case GroupKind::Tombstone:
      llvm_unreachable("sentinel kinds handled above");
    }
    return false;
  }
};

struct GroupKeyHash {
  size_t operator()(const GroupKey &k) const {
    switch (k.kind) {
    case GroupKind::LineAndFunction:
      return llvm::hash_combine(
          static_cast<int>(k.kind), llvm::StringRef(k.file), k.line,
          llvm::StringRef(k.function), static_cast<int>(k.stop_reason),
          k.stop_value, k.has_coord);
    case GroupKind::FunctionOnly:
      return llvm::hash_combine(
          static_cast<int>(k.kind), llvm::StringRef(k.function),
          static_cast<int>(k.stop_reason), k.stop_value, k.has_coord);
    case GroupKind::PCOnly:
      return llvm::hash_combine(static_cast<int>(k.kind), k.pc,
                                static_cast<int>(k.stop_reason), k.stop_value,
                                k.has_coord);
    case GroupKind::FilteredOut:
    case GroupKind::Empty:
    case GroupKind::Tombstone:
      return llvm::hash_value(static_cast<int>(k.kind));
    }
    return 0;
  }
};

namespace llvm {
template <> struct DenseMapInfo<::GroupKey> {
  static ::GroupKey getEmptyKey() {
    ::GroupKey k;
    k.kind = ::GroupKind::Empty;
    return k;
  }
  static ::GroupKey getTombstoneKey() {
    ::GroupKey k;
    k.kind = ::GroupKind::Tombstone;
    return k;
  }
  static unsigned getHashValue(const ::GroupKey &k) {
    return static_cast<unsigned>(::GroupKeyHash{}(k));
  }
  static bool isEqual(const ::GroupKey &lhs, const ::GroupKey &rhs) {
    return lhs == rhs;
  }
};
} // namespace llvm

/// Aggregated representation of all threads sharing one GroupKey.
struct AggregatedThreadGroup {
  GroupKey key;
  size_t thread_count = 0;
  ThreadSP representative_thread;
  /// SymbolContext that produced the group key for the representative thread,
  /// kept around so the renderer can pull display fields (module name, frame
  /// address) without re-resolving.
  SymbolContext representative_sc;
  /// Address used to resolve `representative_sc`. May be the per-warp errorPC.
  lldb::addr_t representative_address = LLDB_INVALID_ADDRESS;
  /// True when grouping is anchored on errorPC rather than the per-thread PC.
  bool used_error_pc = false;
  /// True when the user-selected thread belongs to this group; used to
  /// prefix the rendered row with "*".
  bool contains_selected = false;
  DimSet bx, by, bz, tx, ty, tz;
};

/// Format a DimSet as either name=v, name=[min...max], or name=*.
static void FormatDimSet(Stream &strm, const char *name, const DimSet &dim) {
  if (dim.IsEmpty()) {
    strm.Printf("%s=*", name);
    return;
  }
  if (dim.IsSingle()) {
    strm.Printf("%s=%" PRIu32, name, dim.min_v);
    return;
  }
  if (dim.IsContiguous()) {
    strm.Printf("%s=[%" PRIu32 "...%" PRIu32 "]", name, dim.min_v, dim.max_v);
    return;
  }
  strm.Printf("%s=*", name);
}

/// Format an aggregated blockIdx/threadIdx triple using DimSet wildcards.
static void FormatDim3Set(Stream &strm, const char *prefix, const DimSet &x,
                          const DimSet &y, const DimSet &z) {
  strm.Printf("%s(", prefix);
  FormatDimSet(strm, "x", x);
  strm.PutChar(' ');
  FormatDimSet(strm, "y", y);
  strm.PutChar(' ');
  FormatDimSet(strm, "z", z);
  strm.PutChar(')');
}

/// Snapshot of the inputs we need to build groups, captured up front so we do
/// not hold the thread-list lock while iterating frames and symbols.
struct ThreadSnapshot {
  ThreadSP thread_sp;
  std::optional<nvgpu::Dim3u> block_idx;
  std::optional<nvgpu::Dim3u> thread_idx;
  lldb::addr_t pc = LLDB_INVALID_ADDRESS;
  /// Per-warp errorPC reported by the NVIDIA debugger backend, or
  /// LLDB_INVALID_ADDRESS when no valid errorPC is available. It is read only
  /// for threads stopped by an exception. When a warp hits an exception, the
  /// per-lane PC may have advanced past the actual fault site due to
  /// instruction slippage; errorPC pinpoints the real fault address and lets
  /// us aggregate threads from different warps that hit the same fault.
  lldb::addr_t error_pc = LLDB_INVALID_ADDRESS;
  lldb::StopReason stop_reason = lldb::eStopReasonInvalid;
  uint64_t stop_value = 0;

  /// True only when both logical coordinate groups are available. See
  /// `GroupKey::has_coord`.
  bool HasCoord() const { return block_idx && thread_idx; }
};

/// Accumulate one snapshot into a group: its thread count and per-dim DimSets.
/// The caller is responsible for setting `representative_*` fields on first
/// insertion.
static void AccumulateSnapshotIntoGroup(AggregatedThreadGroup &group,
                                        const ThreadSnapshot &snap) {
  ++group.thread_count;
  // Threads without complete block/thread coordinates still count towards the
  // row's thread total, but contribute no dimension values.
  if (!snap.HasCoord())
    return;
  const nvgpu::Dim3u &block_idx = *snap.block_idx;
  const nvgpu::Dim3u &thread_idx = *snap.thread_idx;
  group.bx.Insert(block_idx.x);
  group.by.Insert(block_idx.y);
  group.bz.Insert(block_idx.z);
  group.tx.Insert(thread_idx.x);
  group.ty.Insert(thread_idx.y);
  group.tz.Insert(thread_idx.z);
}

/// Collect per-thread snapshots needed to build groups. Threads without a
/// register context or PC are dropped here so neither group builder has to
/// special-case them. Threads without a blockIdx or threadIdx are kept
/// without coordinates: an SM-level fault that no lane carries is precisely
/// the thread a user must not miss. List-time filters such as --exceptions
/// are applied later in the group-building phase by routing non-matching
/// threads to a synthetic FilteredOut group.
static llvm::SmallVector<ThreadSnapshot, 64>
CollectThreadSnapshots(Process &process, bool only_threads_with_stop_reason) {
  // Snapshot the list of threads under the list lock, then iterate them
  // outside of it. Looking each thread up by ID inside the loop would be
  // O(N) per call (linear scan + mutex op + UpdateThreadListIfNeeded check),
  // turning the whole collection step quadratic for tens of thousands of
  // GPU lanes.
  llvm::SmallVector<ThreadSP, 64> threads;
  {
    std::lock_guard<std::recursive_mutex> guard(
        process.GetThreadList().GetMutex());
    ThreadList &thread_list = process.GetThreadList();
    uint32_t num_threads = thread_list.GetSize();
    threads.reserve(num_threads);
    for (uint32_t i = 0; i < num_threads; ++i)
      threads.push_back(thread_list.GetThreadAtIndex(i));
  }

  CUDARegisterReader cuda_registers;
  llvm::SmallVector<ThreadSnapshot, 64> snapshots;
  snapshots.reserve(threads.size());

  for (const ThreadSP &thread_sp : threads) {
    if (!thread_sp)
      continue;

    StopInfoSP stop_info_sp = thread_sp->GetStopInfo();
    if (only_threads_with_stop_reason &&
        (!stop_info_sp || !stop_info_sp->ShouldShow()))
      continue;

    RegisterContextSP reg_ctx_sp = thread_sp->GetRegisterContext();
    if (!reg_ctx_sp)
      continue;

    lldb::addr_t pc = reg_ctx_sp->GetPC();
    if (pc == LLDB_INVALID_ADDRESS)
      continue;

    ThreadSnapshot snap;
    snap.thread_sp = thread_sp;
    // A thread without a threadIdx gets no coordinate range whatever its
    // blockIdx, so skip that read: it costs a packet when lldb-server could
    // not send the value, as at a module-load stop.
    snap.thread_idx = cuda_registers.ReadThreadIdx(*reg_ctx_sp);
    if (snap.thread_idx)
      snap.block_idx = cuda_registers.ReadBlockIdx(*reg_ctx_sp);
    snap.pc = pc;
    if (stop_info_sp) {
      snap.stop_reason = stop_info_sp->GetStopReason();
      snap.stop_value = stop_info_sp->GetValue();
    }
    // errorPC locates the fault for the threads that raised it, the threads
    // stopped by an exception. lldb-server sends errorPC only for those, so
    // reading it for any other thread would cost a packet. Every lane of a
    // faulting warp reads the warp's errorPC, live and in a core file; lanes
    // that did not raise the exception are grouped at their own PC.
    if (snap.stop_reason == lldb::eStopReasonException)
      snap.error_pc = cuda_registers.ReadErrorPC(*reg_ctx_sp);
    snapshots.push_back(std::move(snap));
  }
  return snapshots;
}

/// Resolution result for a thread's location: the SymbolContext we used and
/// the address it was resolved from (errorPC when available, otherwise the
/// thread's own PC).
struct ResolvedLocation {
  SymbolContext sc;
  lldb::addr_t address = LLDB_INVALID_ADDRESS;
  /// True when `address` is the per-warp errorPC instead of the per-thread PC.
  bool used_error_pc = false;
};

/// Per-call cache mapping a load address to its resolved SymbolContext. Used
/// to dedupe DWARF lookups across the (potentially tens of thousands of)
/// threads that share a small set of distinct PCs / errorPCs.
using LocationCache = llvm::DenseMap<lldb::addr_t, SymbolContext>;

/// Resolve `pc` to a SymbolContext, consulting `cache` first. Empty
/// SymbolContext on failure (matches existing behaviour).
static SymbolContext ResolveSymbolContextCached(lldb::addr_t pc, Target &target,
                                                LocationCache &cache) {
  auto it = cache.find(pc);
  if (it != cache.end())
    return it->second;
  SymbolContext sc;
  Address addr;
  if (addr.SetLoadAddress(pc, &target))
    addr.CalculateSymbolContext(&sc, eSymbolContextEverything);
  cache[pc] = sc;
  return sc;
}

/// Resolve a thread's location, preferring the per-warp errorPC when
/// available so that warps suffering from exception-induced PC slippage all
/// resolve to the same fault site. SymbolContext lookups are deduped across
/// threads via `cache`.
static ResolvedLocation ResolveLocation(const ThreadSnapshot &snap,
                                        Target &target, LocationCache &cache) {
  ResolvedLocation out;
  if (snap.error_pc != LLDB_INVALID_ADDRESS) {
    out.sc = ResolveSymbolContextCached(snap.error_pc, target, cache);
    out.address = snap.error_pc;
    out.used_error_pc = true;
    return out;
  }
  out.sc = ResolveSymbolContextCached(snap.pc, target, cache);
  out.address = snap.pc;
  return out;
}

/// Test whether a snapshot's stop reason matches a `--stop-reason` filter.
/// An unset filter matches everything; otherwise the snapshot's stop reason
/// must equal the filter exactly. This mirrors the per-thread filtering done
/// by `thread list -v` so both rendering paths agree.
static bool MatchesStopReasonFilter(const ThreadSnapshot &snap,
                                    std::optional<lldb::StopReason> filter) {
  if (!filter)
    return true;
  return snap.stop_reason == *filter;
}

/// Pick the most specific tier (line+function > function-only > pc-only) that
/// the resolved location supports and produce the corresponding GroupKey.
/// When `stop_reason_filter` is set and the snapshot does not match it,
/// returns a synthetic FilteredOut key so all such threads aggregate into a
/// single summary group.
static GroupKey
BuildGroupKey(const ThreadSnapshot &snap, const ResolvedLocation &loc,
              std::optional<lldb::StopReason> stop_reason_filter) {
  GroupKey key;
  if (!MatchesStopReasonFilter(snap, stop_reason_filter)) {
    key.kind = GroupKind::FilteredOut;
    return key;
  }

  key.stop_reason = snap.stop_reason;
  key.stop_value = snap.stop_value;
  key.has_coord = snap.HasCoord();

  ConstString fn = loc.sc.GetFunctionName(Mangled::ePreferDemangled);
  llvm::StringRef fn_ref = fn.GetStringRef();

  if (loc.sc.line_entry.IsValid() &&
      loc.sc.line_entry.line != LLDB_INVALID_LINE_NUMBER && !fn_ref.empty()) {
    key.kind = GroupKind::LineAndFunction;
    key.file = loc.sc.line_entry.GetFile().GetPath(/*denormalize=*/false);
    key.line = loc.sc.line_entry.line;
    key.function = fn_ref.str();
    return key;
  }

  if (!fn_ref.empty()) {
    key.kind = GroupKind::FunctionOnly;
    key.function = fn_ref.str();
    return key;
  }

  key.kind = GroupKind::PCOnly;
  key.pc = loc.address;
  return key;
}

/// Render one aggregated group: count, coordinates with wildcards, stop
/// reason on the first line, then a single indented location line whose
/// contents depend on the group's tier.
static void RenderAggregatedGroup(Stream &strm,
                                  const AggregatedThreadGroup &group) {
  strm.Indent();
  strm.Printf("%c %zu thread(s)", group.contains_selected ? '*' : ' ',
              group.thread_count);

  // For PC-only groups (no function name was resolvable), keep an
  // "at pc=0x..." prefix so users can still navigate to the address. When the
  // group was anchored on the per-warp errorPC (NVIDIA exception), label it
  // as such so it is not confused with the per-thread PC.
  if (group.key.kind == GroupKind::PCOnly) {
    strm.Printf(" at %s=0x%llx", group.used_error_pc ? "errorPC" : "pc",
                static_cast<unsigned long long>(group.key.pc));
  }
  strm.PutCString(": ");

  if (group.key.has_coord) {
    FormatDim3Set(strm, "blockIdx", group.bx, group.by, group.bz);
    strm.PutChar(' ');
    FormatDim3Set(strm, "threadIdx", group.tx, group.ty, group.tz);
  } else {
    // Block/thread coordinates are unknown or incomplete for these threads.
    // Rendering wildcard DimSets as `blockIdx(x=* y=* z=*)` would read as
    // "every block" rather than "coordinates unavailable", so label the row
    // instead: by the thread's own name when it is alone, which is how
    // `thread list -v` identifies it, and neutrally once several threads share
    // one location.
    const char *name = group.thread_count == 1
                           ? group.representative_thread->GetName()
                           : nullptr;
    strm.PutCString(name ? name : "CUDA thread coordinates unavailable");
  }

  if (group.key.kind == GroupKind::FilteredOut) {
    strm.PutCString(", hidden by --stop-reason filter");
    strm.EOL();
    return;
  }

  if (group.key.stop_reason != lldb::eStopReasonInvalid) {
    if (StopInfoSP stop_info = group.representative_thread->GetStopInfo())
      strm.Printf(", stop reason = %s", stop_info->GetDescription());
  }
  strm.EOL();

  strm.IndentMore();
  strm.IndentMore();
  strm.Indent();

  const SymbolContext &sc = group.representative_sc;
  ConstString module_name;
  if (sc.module_sp)
    module_name = sc.module_sp->GetFileSpec().GetFilename();

  switch (group.key.kind) {
  case GroupKind::LineAndFunction: {
    if (module_name)
      strm.Printf("%s`", module_name.GetCString());
    // Display just the basename so the source location reads like the rest
    // of LLDB output (`module`function at file.cu:line`). The full path is
    // retained in the GroupKey for equality so that two files with the same
    // basename but different paths still hash to distinct groups.
    llvm::StringRef basename = llvm::sys::path::filename(group.key.file);
    strm.Printf("%s at %s:%u", group.key.function.c_str(),
                basename.str().c_str(), group.key.line);
    break;
  }
  case GroupKind::FunctionOnly:
    if (module_name)
      strm.Printf("%s`", module_name.GetCString());
    strm.PutCString(group.key.function);
    break;
  case GroupKind::FilteredOut:
  case GroupKind::Empty:
  case GroupKind::Tombstone:
    llvm_unreachable("sentinel kinds handled above or never rendered");
  case GroupKind::PCOnly: {
    // sc.target_sp is not populated by Address::CalculateSymbolContext, so
    // pull the target from the representative thread directly.
    Target &target = group.representative_thread->GetProcess()->GetTarget();
    Address resolved_addr;
    resolved_addr.SetLoadAddress(group.representative_address, &target);
    strm.Printf("0x%0*" PRIx64 " ",
                target.GetArchitecture().GetAddressByteSize() * 2,
                static_cast<uint64_t>(group.representative_address));
    StackFrameSP frame_sp =
        group.representative_thread->GetStackFrameAtIndex(0);
    ExecutionContext exe_ctx(frame_sp);
    sc.DumpStopContext(&strm, exe_ctx.GetBestExecutionContextScope(),
                       resolved_addr,
                       /*show_fullpaths=*/false,
                       /*show_module=*/true, /*show_inlined_frames=*/true,
                       /*show_function_arguments=*/false,
                       /*show_function_name=*/true);
    break;
  }
  }
  strm.EOL();
  strm.IndentLess();
  strm.IndentLess();
}

/// Build aggregated groups using the most specific available identity per
/// thread, then render them in first-seen order. The FilteredOut summary
/// group (when present) is moved to the end of the list so the summary line
/// always trails the real entries.
static size_t
RenderAggregated(Process &process, Stream &strm,
                 bool only_threads_with_stop_reason,
                 std::optional<lldb::StopReason> stop_reason_filter) {
  llvm::SmallVector<ThreadSnapshot, 64> snapshots =
      CollectThreadSnapshots(process, only_threads_with_stop_reason);
  if (snapshots.empty())
    return 0;

  ThreadSP selected_thread = process.GetThreadList().GetSelectedThread();

  // Map each GroupKey to an index into `groups`. Insertion order in `groups`
  // gives us deterministic output; the map is only used for O(1) lookup of
  // an existing group when a snapshot's key matches.
  llvm::DenseMap<GroupKey, size_t> key_to_index;
  llvm::SmallVector<AggregatedThreadGroup, 8> groups;

  Target &target = process.GetTarget();
  LocationCache location_cache;
  for (const ThreadSnapshot &snap : snapshots) {
    ResolvedLocation loc = ResolveLocation(snap, target, location_cache);
    GroupKey key = BuildGroupKey(snap, loc, stop_reason_filter);
    auto [it, inserted] =
        key_to_index.try_emplace(std::move(key), groups.size());
    if (inserted) {
      AggregatedThreadGroup g;
      g.key = it->first;
      g.representative_thread = snap.thread_sp;
      g.representative_sc = loc.sc;
      g.representative_address = loc.address;
      g.used_error_pc = loc.used_error_pc;
      groups.push_back(std::move(g));
    }
    AggregatedThreadGroup &group = groups[it->second];
    AccumulateSnapshotIntoGroup(group, snap);
    if (snap.thread_sp == selected_thread)
      group.contains_selected = true;
  }

  // Move the FilteredOut summary group, if any, to the end of the list so the
  // summary line always trails the real entries. Relative order of the real
  // groups is preserved.
  AggregatedThreadGroup *filtered_it = std::find_if(
      groups.begin(), groups.end(), [](const AggregatedThreadGroup &g) {
        return g.key.kind == GroupKind::FilteredOut;
      });
  if (filtered_it != groups.end())
    std::rotate(filtered_it, filtered_it + 1, groups.end());

  process.GetStatus(strm);

  for (size_t i = 0; i < groups.size(); ++i) {
    if (i > 0)
      strm.EOL();
    RenderAggregatedGroup(strm, groups[i]);
  }
  return groups.size();
}

size_t PlatformNVGPU::GetGPUThreadStatus(
    Process &process, Stream &strm, bool only_threads_with_stop_reason,
    std::optional<lldb::StopReason> stop_reason_filter) {
  return RenderAggregated(process, strm, only_threads_with_stop_reason,
                          stop_reason_filter);
}

namespace {
/// A pattern for a CUDA block or thread index. An axis without a value
/// matches any value.
struct GPUDim3 {
  std::optional<int> x;
  std::optional<int> y;
  std::optional<int> z;

  /// \return
  ///     True if no axis has a value.
  bool IsEmpty() const { return !x && !y && !z; }
};
} // namespace

/// Parse a block or thread index pattern. Supported formats:
/// - Single integer: "5" -> x=5
/// - Parenthesized single: "(5)" -> x=5
/// - Named single: "(x=5)" -> x=5
/// - Tuple: "(5, 2)" -> x=5, y=2
/// - Named tuple: "(x=5 y=2)" or "(x=5, y=2, z=3)"
/// - Mixed: "(5, y=2)" -> x=5, y=2
static llvm::Expected<GPUDim3> ParseGPUCoordinate(llvm::StringRef input) {
  GPUDim3 dim;
  input = input.trim();

  // Check if input is wrapped in parentheses and remove them.
  bool has_parens = false;
  if (input.starts_with("(") && input.ends_with(")")) {
    input = input.substr(1, input.size() - 2).trim();
    has_parens = true;
  }

  // Try to parse as a simple integer first.
  if (!has_parens) {
    int value;
    if (!input.getAsInteger(0, value)) {
      dim.x = value;
      return dim;
    }
  }

  // Parse comma-separated or space-separated values with optional names.
  llvm::SmallVector<llvm::StringRef, 3> parts;
  input.split(parts, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);

  // If no commas, try splitting by spaces.
  if (parts.size() == 1) {
    parts.clear();
    input.split(parts, ' ', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  }

  for (llvm::StringRef part : parts) {
    part = part.trim();
    if (part.empty())
      continue;

    // Check if this is a named coordinate (e.g., "x=5").
    size_t eq_pos = part.find('=');
    if (eq_pos != llvm::StringRef::npos) {
      llvm::StringRef name = part.substr(0, eq_pos).trim();
      llvm::StringRef value_str = part.substr(eq_pos + 1).trim();
      int value;
      if (value_str.getAsInteger(0, value))
        return llvm::createStringError("Invalid coordinate value '" +
                                       value_str + "'");

      if (name == "x")
        dim.x = value;
      else if (name == "y")
        dim.y = value;
      else if (name == "z")
        dim.z = value;
      else
        return llvm::createStringError("Unknown coordinate name '" + name +
                                       "'");
    } else {
      // Unnamed value, assign to x, y, z in order.
      int value;
      if (part.getAsInteger(0, value))
        return llvm::createStringError("Invalid coordinate value '" + part +
                                       "'");

      if (!dim.x)
        dim.x = value;
      else if (!dim.y)
        dim.y = value;
      else if (!dim.z)
        dim.z = value;
      else
        return llvm::createStringError(
            "Too many coordinate values (max 3: x, y, z)");
    }
  }

  if (dim.IsEmpty())
    return llvm::createStringError("No valid coordinates found");

  return dim;
}

/// Parse the pattern of a `thread select` option, whose coordinates \a name
/// describes. An omitted pattern is empty and matches any value.
static llvm::Expected<GPUDim3>
ParseCoordinateOption(std::optional<llvm::StringRef> pattern,
                      llvm::StringRef name) {
  if (!pattern)
    return GPUDim3();
  llvm::Expected<GPUDim3> dim = ParseGPUCoordinate(*pattern);
  if (!dim)
    return llvm::createStringError(
        "Invalid " + name + " format: " + llvm::toString(dim.takeError()));
  return dim;
}

static bool CoordinateMatches(uint32_t actual,
                              const std::optional<int> &requested) {
  if (!requested)
    return true;
  if (*requested < 0)
    return false;
  return static_cast<uint64_t>(actual) == static_cast<uint64_t>(*requested);
}

static bool
CoordinateGroupMatches(const std::optional<nvgpu::Dim3u> &actual,
                       const GPUDim3 &requested,
                       const std::optional<nvgpu::Dim3u> &inherited) {
  if (inherited)
    return actual == inherited;
  if (requested.IsEmpty())
    return true;
  return actual && CoordinateMatches(actual->x, requested.x) &&
         CoordinateMatches(actual->y, requested.y) &&
         CoordinateMatches(actual->z, requested.z);
}

/// Find the first thread, in list order, whose block and thread indices match
/// the patterns.
static ThreadSP FindThreadByCoordinates(const ExecutionContext &exe_ctx,
                                        const GPUDim3 &block_idx,
                                        const GPUDim3 &thread_idx) {
  Process *process = exe_ctx.GetProcessPtr();
  if (!process)
    return nullptr;

  // An omitted group comes from the command's thread. Breakpoint commands,
  // stop hooks and commands run with an explicit execution context have one
  // that need not be the selected thread.
  ThreadSP source_thread_sp = exe_ctx.GetThreadSP();
  llvm::SmallVector<ThreadSP, 64> threads;
  ThreadList &thread_list = process->GetThreadList();
  {
    std::lock_guard<std::recursive_mutex> guard(thread_list.GetMutex());
    const uint32_t num_threads = thread_list.GetSize();
    threads.reserve(num_threads);
    for (uint32_t i = 0; i < num_threads; ++i)
      threads.push_back(thread_list.GetThreadAtIndex(i));
    if (!source_thread_sp)
      source_thread_sp = thread_list.GetSelectedThread();
  }

  CUDARegisterReader cuda_registers;
  std::optional<nvgpu::Dim3u> inherited_block_idx;
  std::optional<nvgpu::Dim3u> inherited_thread_idx;
  if (source_thread_sp && block_idx.IsEmpty() != thread_idx.IsEmpty()) {
    if (RegisterContextSP reg_ctx_sp = source_thread_sp->GetRegisterContext()) {
      if (block_idx.IsEmpty())
        inherited_block_idx = cuda_registers.ReadBlockIdx(*reg_ctx_sp);
      else
        inherited_thread_idx = cuda_registers.ReadThreadIdx(*reg_ctx_sp);
    }
  }

  // A group that neither the pattern nor the selected thread constrains
  // matches any thread, so its register is not read.
  const bool match_block = inherited_block_idx || !block_idx.IsEmpty();
  const bool match_thread = inherited_thread_idx || !thread_idx.IsEmpty();
  for (const ThreadSP &thread_sp : threads) {
    if (!thread_sp)
      continue;
    RegisterContextSP reg_ctx_sp = thread_sp->GetRegisterContext();
    if (!reg_ctx_sp)
      continue;

    if (match_block &&
        !CoordinateGroupMatches(cuda_registers.ReadBlockIdx(*reg_ctx_sp),
                                block_idx, inherited_block_idx))
      continue;
    if (match_thread &&
        !CoordinateGroupMatches(cuda_registers.ReadThreadIdx(*reg_ctx_sp),
                                thread_idx, inherited_thread_idx))
      continue;
    return thread_sp;
  }

  return nullptr;
}

llvm::Expected<lldb::ThreadSP>
PlatformNVGPU::FindGPUThread(const ExecutionContext &exe_ctx,
                             std::optional<llvm::StringRef> block_idx,
                             std::optional<llvm::StringRef> thread_idx) {
  llvm::Expected<GPUDim3> block_pattern =
      ParseCoordinateOption(block_idx, "block index");
  if (!block_pattern)
    return block_pattern.takeError();
  llvm::Expected<GPUDim3> thread_pattern =
      ParseCoordinateOption(thread_idx, "thread index");
  if (!thread_pattern)
    return thread_pattern.takeError();
  return FindThreadByCoordinates(exe_ctx, *block_pattern, *thread_pattern);
}
