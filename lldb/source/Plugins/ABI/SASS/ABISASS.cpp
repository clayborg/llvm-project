//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ABISASS.h"

#include <optional>

#include "cudadebugger.h"

#include "lldb/Core/Address.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Symbol/UnwindPlan.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Utility/RegisterValue.h"
#include "lldb/Utility/Status.h"

#include "lldb/Utility/NVGPU/SASSRegisterNumbers.h"

using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE(ABISASS)

bool ABISASS::IsDefaultAddressSpace(lldb::addr_space_t addr_space) const {
  return addr_space == ptxGlobalStorage ||
         addr_space == LLDB_DEFAULT_ADDRESS_SPACE;
}

lldb::addr_space_t ABISASS::GetDefaultStackAddressSpace() const {
  // SASS uses local address space for saved registers
  return ptxLocalStorage;
}

std::string ABISASS::MapAddressSpaceName(lldb::addr_space_t addr_space) const {
  switch (addr_space) {
  case ptxConstStorage:
    return "const";
  case ptxLocalStorage:
    return "local";
  case ptxParamStorage:
    return "param";
  case ptxSharedStorage:
    return "shared";
  case ptxSurfStorage:
    return "surface";
  case ptxTexStorage:
    return "texture";
  case ptxTexSamplerStorage:
    return "texture_sampler";
  case ptxGenericStorage:
    return "generic";
  default:
    return "";
  }
}

Status ABISASS::SetReturnValueObject(lldb::StackFrameSP &frame_sp,
                                     lldb::ValueObjectSP &new_value) {
  return Status::FromErrorString(
      "Setting return values not supported for SASS");
}

ValueObjectSP ABISASS::GetReturnValueObjectImpl(Thread &thread,
                                                CompilerType &ast_type) const {
  return ValueObjectSP();
}

UnwindPlanSP ABISASS::CreateFunctionEntryUnwindPlan() {
  // At a function's first instruction LLDB would use a plan returned here
  // instead of the function's CFI. Before the prologue runs, a device
  // function's caller is in RA (R20-R21), but a kernel has no caller, and its
  // R1 and RA hold whatever the launch left in them. Only the CFI tells the
  // two apart (a kernel's CIE has no return address column), so return no
  // plan. A function without CFI gets the default plan.
  return nullptr;
}

UnwindPlanSP ABISASS::CreateDefaultUnwindPlan() {
  // Per SASS ABI: Before a function modifies a preserved (callee-save)
  // register, it must save the value. This includes R2 (when used as FP)
  // and R20-R21 (return address), which are stored in the Local Storage area.
  //
  // DWARF has limitations with NVGPU register layout:
  // 1. PC is 64-bit while other registers are 32-bit
  // 2. Return address spans R20/R21 (composite) - DWARFv5 can't describe this
  // today.
  //    TODO: Add support for DWARFv6 composite descriptions (e.g. DW_OP_piece)
  //    for return_address_register in the future.
  //
  // Solution: Use LLVM register numbers with our composite RA register

  auto plan_sp = std::make_shared<UnwindPlan>(eRegisterKindLLDB);
  plan_sp->SetSourceName("SASS default unwind plan");
  plan_sp->SetSourcedFromCompiler(eLazyBoolNo);
  plan_sp->SetUnwindPlanValidAtAllInstructions(eLazyBoolNo);
  plan_sp->SetUnwindPlanForSignalTrap(eLazyBoolNo);

  UnwindPlan::Row row;
  const uint32_t lldb_sp = sass::regnum::LLDB_SP;
  const uint32_t lldb_pc = sass::regnum::LLDB_PC;
  // This is our composite R20:R21 register
  const uint32_t lldb_ra = sass::regnum::LLDB_RA;

  // CFA is the stack pointer
  row.GetCFAValue().SetIsRegisterPlusOffset(lldb_sp, 0);
  row.SetUnspecifiedRegistersAreUndefined(false);

  // Set PC to be in the return address register
  row.SetRegisterLocationToRegister(lldb_pc, lldb_ra, /*can_replace*/ true);

  // The row has no rule for the caller's RA. To call this function, the
  // caller loaded this function's return address into R20:R21, so its own
  // return address is no longer there, and this plan cannot know where the
  // caller saved it. Marking RA "same" would give a caller unwound with this
  // plan its own PC as its caller's PC.

  plan_sp->AppendRow(row);
  plan_sp->SetReturnAddressRegister(lldb_ra);

  return plan_sp;
}

// GPU code only runs from loaded cubins, so a caller PC that is not in a code
// section of a loaded module is not a real return address. This catches, for
// example, a kernel's RA when it holds unrelated data that points outside
// loaded code.
bool ABISASS::CodeAddressIsValid(lldb::addr_t pc) {
  ProcessSP process_sp = GetProcessSP();
  if (!process_sp)
    return true;
  // Resolve as RegisterContextUnwind does, so that a return address at the end
  // of a section is accepted by both.
  Address addr;
  if (!process_sp->GetTarget().ResolveLoadAddress(
          pc, addr, SectionLoadHistory::eStopIDNow, /*allow_section_end=*/true))
    return false;
  // A core loads each cubin at its file addresses, so a relocated cubin's
  // first PT_LOAD segment becomes a container at address 0, executable if the
  // segment is, while its code sections sit at their device addresses. An
  // address that no section inside the container covers resolves to the
  // container itself, which holds no code.
  SectionSP section_sp = addr.GetSection();
  return section_sp && section_sp->GetType() != eSectionTypeContainer &&
         (section_sp->GetPermissions() & ePermissionsExecutable);
}

bool ABISASS::RegisterIsVolatile(const RegisterInfo *reg_info) {
  // Default SASS Register ABI:
  // - Scratch (volatile/caller-save): r0, r3, r4-r15, r32-r35, r40-r43,
  //   r48-r51, r56-r59, and groups r64-r67, r72-r75, etc (every other group of
  //   4).
  // - Preserved (non-volatile/callee-save): r2, r16-r31, r36-r39, r44-r47,
  //   r52-r55, r60-r62, and groups r68-r71, r76-r79, etc (every other group of
  //   4).
  // - Special: r1 (stack pointer), r2 (frame pointer when used),
  //   r20-r21 (64-bit return address), r255 (zero).
  //
  // NOTE: This implements the DEFAULT ABI. SASS allows customization of:
  // - Parameter registers (default: start at r4).
  // - Return address register (default: r20-r21).
  // - Caller/callee save classification.
  //
  // TODO: Custom ABIs require runtime detection.

  if (!reg_info)
    return true;

  const uint32_t dwarf_regnum = reg_info->kinds[eRegisterKindDWARF];
  if (dwarf_regnum == LLDB_INVALID_REGNUM)
    return true;

  // For CUDA-encoded registers, extract the register number.
  const uint32_t reg_class = sass::regnum::GetDWARFRegisterClass(dwarf_regnum);
  const uint32_t reg_num = sass::regnum::GetDWARFRegisterNumber(dwarf_regnum);

  // Handle non-CUDA encoded special registers.
  if (reg_class == 0) {
    // PC, ErrorPC, etc are considered volatile.
    return true;
  }

  // Handle regular registers.
  if (reg_class == REG_CLASS_REG_FULL) {
    // Special registers.
    if (reg_num == sass::regnum::SASS_SP)   // r1: Stack pointer.
      return false;                         // Preserved
    if (reg_num == sass::regnum::SASS_FP)   // r2: Frame pointer (when used).
      return false;                         // Preserved
    if (reg_num == sass::regnum::SASS_ZERO) // r255: Zero register.
      return false;                         // Special, never changes

    // Preserved (callee-save) registers.
    if (reg_num >= 16 && reg_num <= 31) // r16-r31
      return false;
    if (reg_num >= 36 && reg_num <= 39) // r36-r39
      return false;
    if (reg_num >= 44 && reg_num <= 47) // r44-r47
      return false;
    if (reg_num >= 52 && reg_num <= 55) // r52-r55
      return false;
    if (reg_num >= 60 && reg_num <= 62) // r60-r62
      return false;

    // Preserved registers in groups of 4.
    for (uint32_t base = 68; base <= 252; base += 8) {
      if (reg_num >= base && reg_num <= base + 3)
        return false; // r68-r71, r76-r79, etc.
    }

    // All other registers are scratch (caller-save/volatile).
    return true;
  }

  // Handle uniform registers.
  if (reg_class == REG_CLASS_UREG_FULL) {
    // UR255 is the uniform zero register.
    if (reg_num == sass::regnum::SASS_ZERO)
      return false; // Special, never changes.

    // All other uniform registers are considered volatile.
    return true;
  }

  // For any other register class, assume volatile.
  return true;
}

bool ABISASS::RegisterIsSIMDScoped(const RegisterInfo *reg_info) {
  if (!reg_info)
    return false;

  const uint32_t dwarf_regnum = reg_info->kinds[eRegisterKindDWARF];
  if (dwarf_regnum == LLDB_INVALID_REGNUM)
    return false;

  switch (sass::regnum::GetDWARFRegisterClass(dwarf_regnum)) {
  case sass::regnum::REG_CLASS_UREG_PRED:
  case sass::regnum::REG_CLASS_UREG_HALF:
  case sass::regnum::REG_CLASS_UREG_FULL:
    return true;
  default:
    return false;
  }
}

bool ABISASS::GetFallbackRegisterLocation(
    const RegisterInfo *reg_info,
    UnwindPlan::Row::AbstractRegisterLocation &unwind_regloc) {
  /// Workaround for nvcc compiler bug in DWARF CFI generation.
  ///
  /// The CIE correctly marks SP (R1) as "same value" for the initial state.
  /// However, when the FDE changes the CFA offset (e.g., from SP+0 to SP+8),
  /// nvcc fails to emit a corresponding DW_CFA_val_offset or similar rule to
  /// update SP, leaving the CIE's "same" rule in effect. This causes LLDB's
  /// unwinder to believe SP doesn't change between frames, resulting in
  /// identical CFA values and triggering loop detection.
  ///
  /// Evidence from cuobjdump output:
  /// - CIE says: CFA=SP+0, SP=<same>  (correct at function entry)
  /// - FDE says: CFA=SP+8, [no SP rule]  (missing DW_CFA_val_offset for SP!)
  /// - Result: CFA=SP+8, SP=<same> (inherited from CIE, contradictory!)
  ///
  /// The FDE should have added: DW_CFA_val_offset R1, 0 (meaning SP=CFA).
  /// Since we can't fix the compiler, we override the inherited "same value"
  /// rule here by specifying that SP equals the CFA.
  ///
  /// This override is called from RegisterContextUnwind when DWARF marks SP as
  /// "same", allowing us to substitute the missing rule: SP = CFA + 0.
  if (reg_info->kinds[eRegisterKindGeneric] == LLDB_REGNUM_GENERIC_SP) {
    unwind_regloc.SetIsCFAPlusOffset(0);
    return true;
  }

  // For other registers, use the default ABI behavior
  return ABI::GetFallbackRegisterLocation(reg_info, unwind_regloc);
}

// Static Functions.

ABISP
ABISASS::CreateInstance(lldb::ProcessSP process_sp, const ArchSpec &arch) {

  if (arch.IsNVPTX())
    return ABISP(new ABISASS(std::move(process_sp), MakeMCRegisterInfo(arch)));

  return ABISP();
}

void ABISASS::Initialize() {
  PluginManager::RegisterPlugin(
      GetPluginNameStatic(), "ABI for SASS targets (64-bit)", CreateInstance);
}

void ABISASS::Terminate() { PluginManager::UnregisterPlugin(CreateInstance); }
