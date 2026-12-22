//===-- ABIAMDGPU.h ---------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_ABI_AMDGPU_ABIAMDGPU_H
#define LLDB_SOURCE_PLUGINS_ABI_AMDGPU_ABIAMDGPU_H

#include "lldb/Target/ABI.h"

/// AMDGPU device calls and kernel exits. Unwinding uses the compiler's CFI.
class ABIAMDGPU : public lldb_private::RegInfoBasedABI {
public:
  size_t GetRedZoneSize() const override { return 0; }

  bool PrepareTrivialCall(lldb_private::Thread &thread, lldb::addr_t sp,
                          lldb::addr_t func_addr, lldb::addr_t return_addr,
                          llvm::ArrayRef<lldb::addr_t> args) const override {
    return false;
  }

  bool GetArgumentValues(lldb_private::Thread &thread,
                         lldb_private::ValueList &values) const override {
    return false;
  }

  lldb_private::Status
  SetReturnValueObject(lldb::StackFrameSP &frame_sp,
                       lldb::ValueObjectSP &new_value) override {
    return lldb_private::Status::FromErrorString(
        "setting a return value is not supported for AMDGPU");
  }

  lldb::ValueObjectSP
  GetReturnValueObjectImpl(lldb_private::Thread &thread,
                           lldb_private::CompilerType &type) const override;

  // There is no fixed frame layout for an architectural default to describe.
  lldb::UnwindPlanSP CreateFunctionEntryUnwindPlan() override { return {}; }
  lldb::UnwindPlanSP CreateDefaultUnwindPlan() override { return {}; }

  // Treat every register as preserved across calls, as unwinding did before
  // there was an AMDGPU ABI.
  bool RegisterIsVolatile(const lldb_private::RegisterInfo *reg_info) override {
    return false;
  }

  std::vector<lldb::addr_t>
  GetFrameExitAddresses(lldb_private::StackFrame &frame) const override;

  bool ReturnsAffectInactiveLanes() const override { return true; }

  bool StepOverStopsOnInactiveLanes() const override;

  // A CFA is an offset into the lane's private segment, which starts at 0 with
  // the kernel's frame.
  bool CallFrameAddressIsValid(lldb::addr_t cfa) override {
    return cfa != LLDB_INVALID_ADDRESS;
  }

  // Instructions are dword aligned.
  bool CodeAddressIsValid(lldb::addr_t pc) override { return (pc & 3) == 0; }

  const lldb_private::RegisterInfo *
  GetRegisterInfoArray(uint32_t &count) override {
    count = 0;
    return nullptr;
  }

  static void Initialize();
  static void Terminate();

  static lldb::ABISP CreateInstance(lldb::ProcessSP process_sp,
                                    const lldb_private::ArchSpec &arch);

  static llvm::StringRef GetPluginNameStatic() { return "amdgpu"; }

  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }

private:
  using lldb_private::RegInfoBasedABI::RegInfoBasedABI;
};

#endif // LLDB_SOURCE_PLUGINS_ABI_AMDGPU_ABIAMDGPU_H
