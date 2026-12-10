//===-- ProcessAmdGpuCore.h -----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Notes about Linux Process core dumps:
//  1) Linux core dump is stored as ELF file.
//  2) The ELF file's PT_NOTE and PT_LOAD segments describes the program's
//     address space and thread contexts.
//  3) PT_NOTE segment contains note entries which describes a thread context.
//  4) PT_LOAD segment describes a valid contiguous range of process address
//     space.
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_PROCESSAMDGPUCORE_H
#define LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_PROCESSAMDGPUCORE_H

#include "../elf-core/ProcessElfEmbeddedCore.h"
#include <amd-dbgapi/amd-dbgapi.h>

class ProcessAmdGpuCore : public ProcessElfEmbeddedCore {
public:
  static void Initialize();

  static void Terminate();

  static void DebuggerInitialize(lldb_private::Debugger &debugger);

  static llvm::StringRef GetPluginNameStatic() { return "amdgpu-core"; }

  static llvm::StringRef GetPluginDescriptionStatic();

  static std::shared_ptr<ProcessElfEmbeddedCore>
  CreateInstance(std::shared_ptr<ProcessElfCore> cpu_core_process,
                 lldb::ListenerSP listener_sp,
                 const lldb_private::FileSpec *crash_file);

  // Constructors and Destructors
  ProcessAmdGpuCore(std::shared_ptr<ProcessElfCore> cpu_core_process,
                    lldb::TargetSP target_sp, lldb::ListenerSP listener_sp,
                    const lldb_private::FileSpec &core_file)
      : ProcessElfEmbeddedCore(target_sp, /*cpu_core_process=*/cpu_core_process,
                               listener_sp, core_file) {}

  ~ProcessAmdGpuCore() override;

  bool CanDebug(lldb::TargetSP target_sp,
                bool plugin_specified_by_name) override {
    return true;
  }

  // Creating a new process, or attaching to an existing one
  lldb_private::Status DoLoadCore() override;

  lldb_private::DynamicLoader *GetDynamicLoader() override;

  llvm::Error LoadModules() override;

  // PluginInterface protocol
  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }

protected:
  bool DoUpdateThreadList(lldb_private::ThreadList &old_thread_list,
                          lldb_private::ThreadList &new_thread_list) override;

  // Bring base class DoReadMemory overloads into scope
  // so that it won't be hidden by the DoReadMemory() override below
  using ProcessElfEmbeddedCore::DoReadMemory;
  llvm::Expected<lldb::addr_t>
  ConvertAddressSpace(const lldb_private::AddressSpec &addr_spec,
                      lldb::addr_space_t to_space) override;

  size_t DoReadMemory(const lldb_private::AddressSpec &addr_spec,
                      const lldb_private::AddressSpaceInfo &info, void *buf,
                      size_t size, lldb_private::Status &error) override;

private:
  bool initRocm();
  lldb_private::Status ProcessPendingEvents();
  const lldb_private::ArchSpec &GetArchitecture();

  void AddThread(amd_dbgapi_wave_id_t wave_id);

  amd_dbgapi_architecture_id_t m_architecture_id = AMD_DBGAPI_ARCHITECTURE_NONE;
  amd_dbgapi_process_id_t m_gpu_pid = AMD_DBGAPI_PROCESS_NONE;
  lldb_private::ArchSpec m_arch;
};

#endif // LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_PROCESSAMDGPUCORE_H
