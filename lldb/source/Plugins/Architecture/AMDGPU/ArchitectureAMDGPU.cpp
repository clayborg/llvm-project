//===-- ArchitectureAMDGPU.cpp -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ArchitectureAMDGPU.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Utility/ArchSpec.h"

using namespace lldb;
using namespace lldb_private;

LLDB_PLUGIN_DEFINE(ArchitectureAMDGPU)

// Register the client-side architecture factory.
void ArchitectureAMDGPU::Initialize() {
  PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                "AMDGPU-specific algorithms",
                                &ArchitectureAMDGPU::Create);
}

// Remove the factory when the plug-in shuts down.
void ArchitectureAMDGPU::Terminate() {
  PluginManager::UnregisterPlugin(&ArchitectureAMDGPU::Create);
}

// Match AMDGCN only; this does not imply an ordering for R600.
std::unique_ptr<Architecture> ArchitectureAMDGPU::Create(const ArchSpec &arch) {
  if (arch.GetMachine() != llvm::Triple::amdgcn)
    return nullptr;
  return std::make_unique<ArchitectureAMDGPU>();
}

CFAComparison ArchitectureAMDGPU::CompareCFAs(addr_t lhs, addr_t rhs) const {
  // Keep inline-frame and invalid-CFA handling in StackID. Zero is valid.
  if (lhs == rhs || lhs == LLDB_INVALID_ADDRESS || rhs == LLDB_INVALID_ADDRESS)
    return CFAComparison::NoOpinion;

  // AMDGPU scratch stacks grow upward, so a larger CFA is younger.
  return lhs > rhs ? CFAComparison::Younger : CFAComparison::Older;
}
