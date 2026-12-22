//===-- ABIAMDGPU.cpp -----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ABIAMDGPU.h"

#include "lldb/Core/Disassembler.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Interpreter/OptionValueBoolean.h"
#include "lldb/Interpreter/OptionValueProperties.h"
#include "lldb/Symbol/CompilerType.h"
#include "lldb/Symbol/Function.h"
#include "lldb/Target/ExecutionContext.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/RegisterContext.h"
#include "lldb/Target/StackFrame.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/Flags.h"
#include "lldb/Utility/RegisterValue.h"
#include "lldb/ValueObject/ValueObjectConstResult.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/Support/Error.h"
#include "llvm/TargetParser/Triple.h"
#include <algorithm>
#include <cstring>
#include <memory>

using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE(ABIAMDGPU)

static constexpr llvm::StringLiteral g_lane_divergence_support =
    "lane-divergence-support";

static void RegisterSettings(Debugger &debugger) {
  llvm::StringRef name = ABIAMDGPU::GetPluginNameStatic();
  if (PluginManager::GetSettingForProcessPlugin(debugger, name))
    return;

  auto properties_sp = std::make_shared<OptionValueProperties>(name);
  properties_sp->AppendProperty(
      g_lane_divergence_support,
      "Follow the selected lane when stepping over source lines. Disable to "
      "follow the wave even when the selected lane is inactive. Does not "
      "affect 'thread step-out' or 'thread until'.",
      /*is_global=*/true, std::make_shared<OptionValueBoolean>(true));
  PluginManager::CreateSettingForProcessPlugin(debugger, properties_sp,
                                               "Settings for AMDGPU processes.",
                                               /*is_global_property=*/true);
}

bool ABIAMDGPU::StepOverStopsOnInactiveLanes() const {
  ProcessSP process_sp = GetProcessSP();
  if (!process_sp)
    return false;
  OptionValuePropertiesSP settings_sp =
      PluginManager::GetSettingForProcessPlugin(
          process_sp->GetTarget().GetDebugger(), GetPluginNameStatic());
  if (!settings_sp)
    return false;
  OptionValueSP option_sp =
      settings_sp->GetValueForKey(nullptr, g_lane_divergence_support);
  return option_sp && !option_sp->GetValueAs<bool>().value_or(true);
}

ValueObjectSP ABIAMDGPU::GetReturnValueObjectImpl(Thread &thread,
                                                  CompilerType &type) const {
  std::optional<lldb::tid_t> lane = thread.GetLaneID();
  if (!lane || !thread.GetIsActive())
    return {};

  // For _BitInt, the storage size can hide the position of the sign bit.
  if (!Flags(type.GetTypeInfo()).AllSet(eTypeIsBuiltIn | eTypeIsScalar))
    return {};

  std::optional<uint64_t> size =
      llvm::expectedToOptional(type.GetByteSize(&thread));
  RegisterContextSP reg_ctx = thread.GetRegisterContext();
  if (!size || *size == 0 || *size > 8 || !reg_ctx)
    return {};

  // A scalar result occupies v0 and, for a 64-bit value, v1. Each VGPR
  // holds one dword per lane.
  auto data = std::make_shared<DataBufferHeap>(*size, 0);
  for (uint64_t offset = 0; offset < *size; offset += 4) {
    const RegisterInfo *reg_info =
        reg_ctx->GetRegisterInfoByName(offset == 0 ? "v0" : "v1");
    RegisterValue reg_value;
    if (!reg_info || !reg_ctx->ReadRegister(reg_info, reg_value) ||
        *lane >= reg_value.GetByteSize() / 4)
      return {};
    const uint8_t *lane_bytes =
        static_cast<const uint8_t *>(reg_value.GetBytes()) + *lane * 4;
    memcpy(data->GetBytes() + offset, lane_bytes,
           std::min<uint64_t>(4, *size - offset));
  }

  return ValueObjectConstResult::Create(
      &thread, type, ConstString(""), data, eByteOrderLittle,
      thread.GetProcess()->GetAddressByteSize());
}

std::vector<addr_t> ABIAMDGPU::GetFrameExitAddresses(StackFrame &frame) const {
  // A kernel has no return PC. Stop before the wave disappears if it never
  // reaches the requested line.
  Function *function = frame.GetSymbolContext(eSymbolContextFunction).function;
  if (!function)
    return {};

  ExecutionContext exe_ctx(frame);
  DisassemblerSP disasm_sp = function->GetInstructions(exe_ctx, nullptr);
  if (!disasm_sp)
    return {};

  std::vector<addr_t> exits;
  for (const InstructionSP &inst :
       disasm_sp->GetInstructionList().Instructions()) {
    if (llvm::StringRef(inst->GetMnemonic(&exe_ctx)) != "s_endpgm")
      continue;
    addr_t addr = inst->GetAddress().GetLoadAddress(exe_ctx.GetTargetPtr());
    if (addr == LLDB_INVALID_ADDRESS || addr == frame.GetStackID().GetPC())
      return {};
    exits.push_back(addr);
  }
  return exits;
}

ABISP ABIAMDGPU::CreateInstance(ProcessSP process_sp, const ArchSpec &arch) {
  if (arch.GetTriple().getArch() != llvm::Triple::amdgcn)
    return {};
  if (process_sp)
    RegisterSettings(process_sp->GetTarget().GetDebugger());

  // The AMDGPU plug-in can be built without the LLVM AMDGPU backend.
  // The process supplies the registers we need to read return values.
  std::unique_ptr<llvm::MCRegisterInfo> reg_info_up = MakeMCRegisterInfo(arch);
  if (!reg_info_up)
    reg_info_up = std::make_unique<llvm::MCRegisterInfo>();
  return ABISP(new ABIAMDGPU(std::move(process_sp), std::move(reg_info_up)));
}

void ABIAMDGPU::Initialize() {
  PluginManager::RegisterPlugin(
      GetPluginNameStatic(), "ABI for AMDGPU device functions", CreateInstance);
}

void ABIAMDGPU::Terminate() { PluginManager::UnregisterPlugin(CreateInstance); }
