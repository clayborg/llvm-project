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
