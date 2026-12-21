//===-- ArchitectureAMDGPU.h ------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_ARCHITECTURE_AMDGPU_ARCHITECTUREAMDGPU_H
#define LLDB_SOURCE_PLUGINS_ARCHITECTURE_AMDGPU_ARCHITECTUREAMDGPU_H

#include "lldb/Core/Architecture.h"

namespace lldb_private {

/// Client-side policies for AMDGCN targets, independent of the transport.
class ArchitectureAMDGPU final : public Architecture {
public:
  static llvm::StringRef GetPluginNameStatic() { return "amdgpu"; }
  static void Initialize();
  static void Terminate();

  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }

  void OverrideStopInfo(Thread &thread) const override {}

  /// Order frames on an upward-growing scratch stack.
  CFAComparison CompareCFAs(lldb::addr_t lhs, lldb::addr_t rhs) const override;

private:
  static std::unique_ptr<Architecture> Create(const ArchSpec &arch);
};

} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_ARCHITECTURE_AMDGPU_ARCHITECTUREAMDGPU_H
