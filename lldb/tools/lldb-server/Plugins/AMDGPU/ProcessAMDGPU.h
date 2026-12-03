//===-- ProcessAMDGPU.h ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TOOLS_LLDB_SERVER_PROCESSAMDGPU_H
#define LLDB_TOOLS_LLDB_SERVER_PROCESSAMDGPU_H

#include "AmdDbgApiHelpers.h"
#include "GpuModuleManager.h"
#include "ThreadAMDGPU.h"
#include "WaveAMDGPU.h"
#include "lldb/Host/common/NativeProcessProtocol.h"
#include "lldb/Utility/ProcessInfo.h"
#include <amd-dbgapi/amd-dbgapi.h>
#include <optional>
#include <vector>

namespace lldb_private {
namespace lldb_server {

class LLDBServerPluginAMDGPU;
/// \class ProcessAMDGPU
/// Abstract class that extends \a NativeProcessProtocol for a mock GPU. This
/// class is used to unit testing the GPU plugins in lldb-server.
class ProcessAMDGPU : public NativeProcessProtocol {
  // TODO: change NativeProcessProtocol::GetArchitecture() to return by value
  mutable ArchSpec m_arch;
  ProcessInstanceInfo m_process_info;

public:
  ProcessAMDGPU(lldb::pid_t pid, NativeDelegate &delegate,
                LLDBServerPluginAMDGPU *plugin,
                amd_dbgapi_architecture_id_t architecture_id);

  Status Resume(const ResumeActionList &resume_actions) override;

  Status Halt() override;

  Status Detach() override;

  /// Sends a process a UNIX signal \a signal.
  ///
  /// \return
  ///     Returns an error object.
  Status Signal(int signo) override;

  /// Tells a process to interrupt all operations as if by a Ctrl-C.
  ///
  /// The default implementation will send a local host's equivalent of
  /// a SIGSTOP to the process via the NativeProcessProtocol::Signal()
  /// operation.
  ///
  /// \return
  ///     Returns an error object.
  Status Interrupt() override;

  Status Kill() override;

  Status ReadMemory(const ProcessAddress &process_addr, void *buf, size_t size,
                    size_t &bytes_read) override;

  Status WriteMemory(lldb::addr_t addr, const void *buf, size_t size,
                     size_t &bytes_written) override;

  std::vector<AddressSpaceInfo> GetAddressSpaces() override;

  lldb::addr_t GetSharedLibraryInfoAddress() override;

  size_t UpdateThreads() override;

  const ArchSpec &GetArchitecture() const override;

  // Breakpoint functions
  Status SetBreakpoint(lldb::addr_t addr, uint32_t size,
                       bool hardware) override;
  Status RemoveBreakpoint(lldb::addr_t addr, bool hardware = false) override;

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
  GetAuxvData() const override;

  Status GetLoadedModuleFileSpec(const char *module_path,
                                 FileSpec &file_spec) override;

  Status GetFileLoadAddress(const llvm::StringRef &file_name,
                            lldb::addr_t &load_addr) override;

  bool GetProcessInfo(ProcessInstanceInfo &info) override;

  // Custom accessors
  void SetLaunchInfo(ProcessLaunchInfo &launch_info);

  std::optional<GPUDynamicLoaderResponse>
  GetGPUDynamicLoaderLibraryInfos(const GPUDynamicLoaderArgs &args) override;

  /// Called when the native process exits to exit the GPU process
  void HandleNativeProcessExit(const WaitStatus &exit_status);

  /// Get told that the native process exited. lldb then detaches from this
  /// process, which has nothing left in the AMD debug library.
  void SetNativeProcessExited() { m_native_process_exited = true; }

  /// Detach from the AMD debug library without ending this process, when the
  /// native process execs or the GDB server detaches from it. The detach
  /// resumes the stopped waves.
  Status DetachFromLibrary();

  bool handleWaveStop(amd_dbgapi_event_id_t eventId);

  bool handleDebugEvent(amd_dbgapi_event_id_t eventId,
                        amd_dbgapi_event_kind_t eventKind);

  /// Read the code object list from the AMD debug library and record which
  /// code objects are loaded. Returns false if the list can't be read.
  bool UpdateCodeObjectList();

  /// Stop the waves of a program that ran before the debugger attached, as
  /// ROCgdb does. The process reports its stop once they have all stopped.
  Status StopWavesAfterAttach();

  /// Advance the asynchronous all-stop operation. Each call reconciles the
  /// live wave list, requests any running waves to stop, and checks whether
  /// all requested stop events have been processed. Returns false while the
  /// operation is still pending and true once every live wave is stopped.
  llvm::Expected<bool> AdvanceStopAllWaves();

  bool IsStoppingAllWaves() const { return m_stopping_all_waves; }
  bool IsInterruptPending() const { return m_interrupt_pending; }

  bool HasDyldChangesToReport() const {
    return m_gpu_module_manager.HasChangedCodeObjects();
  }

  amd_dbgapi_process_id_t GetDbgApiProcessID() const {
    return amd_dbgapi_process_id_t{m_pid};
  }

  amd_dbgapi_architecture_id_t GetDbgApiArchitectureID() const {
    return m_architecture_id;
  }

  LLDBServerPluginAMDGPU *m_debugger = nullptr;
  GpuModuleManager m_gpu_module_manager;

  enum class State {
    Initializing,
    ModuleLoadStopped,
    Running,
    GPUStopped,
  };
  State m_gpu_state = State::Initializing;
  std::vector<amd_dbgapi_wave_id_t> m_wave_ids;

  ThreadAMDGPU *GetCurrentThreadAMDGPU() {
    return static_cast<ThreadAMDGPU *>(GetCurrentThread());
  }

  void ForEachThread(
      std::function<lldb_private::IterationAction(ThreadAMDGPU &)> const
          &callback);

protected:
  llvm::Expected<llvm::ArrayRef<uint8_t>>
  GetSoftwareBreakpointTrapOpcode(size_t size_hint) override;

private:
  amd_dbgapi_architecture_id_t m_architecture_id = AMD_DBGAPI_ARCHITECTURE_NONE;
  std::vector<uint8_t> m_breakpoint_trap_opcode;
  WaveIdMap<std::shared_ptr<WaveAMDGPU>> m_waves;
  // Physical wave from the latest stop event awaiting current-thread
  // selection after its logical lane threads are refreshed.
  std::optional<amd_dbgapi_wave_id_t> m_pending_notification_wave_id;

  // Waves with an outstanding amd_dbgapi_wave_stop request.
  WaveIdSet m_waves_pending_stop;

  // True while waiting for every live wave to stop.
  bool m_stopping_all_waves = false;

  // True while an interrupt-driven all-stop operation is pending.
  bool m_interrupt_pending = false;

  // True once the native process has exited, along with the waves and the
  // GPU memory.
  bool m_native_process_exited = false;

  // True once this process was detached from the AMD debug library while its
  // native process lives on, as after an exec.
  bool m_detached_from_library = false;

  /// Whether the AMD debug library still debugs this process.
  bool IsAttachedToLibrary() const {
    return !m_native_process_exited && !m_detached_from_library;
  }

  // Tracks whether dbgapi is currently preventing new waves from being
  // created.
  bool m_wave_creation_stopped = false;

  WaveAMDGPU &GetOrCreateWave(amd_dbgapi_wave_id_t wave_id);
  llvm::Error SetWaveCreationStopped(bool stopped);
  void UpdateWaveList();
  llvm::Expected<DbgApiClientMemoryPtr<amd_dbgapi_wave_id_t>>
  GetWaveList(size_t *count, amd_dbgapi_changed_t *changed);
  llvm::Expected<DbgApiWaveInfo> GetWaveInfo(amd_dbgapi_wave_id_t wave_id);
  void UpdateThreadListFromWaves();
  ThreadAMDGPU *FindThread(std::function<bool(ThreadAMDGPU &)> pred);
  lldb::tid_t ChooseCurrentThread();
  void UpdateCurrentThread();
};

class ProcessManagerAMDGPU : public NativeProcessProtocol::Manager {
public:
  ProcessManagerAMDGPU(MainLoop &mainloop)
      : NativeProcessProtocol::Manager(mainloop) {}

  llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
  Launch(ProcessLaunchInfo &launch_info,
         NativeProcessProtocol::NativeDelegate &native_delegate) override;

  NativeProcessProtocol::Extension GetSupportedExtensions() const override {
    return NativeProcessProtocol::Extension::lldb_settings |
           NativeProcessProtocol::Extension::address_spaces;
  }

  llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
  Attach(lldb::pid_t pid,
         NativeProcessProtocol::NativeDelegate &native_delegate) override;

  LLDBServerPluginAMDGPU *m_debugger = nullptr;
  amd_dbgapi_architecture_id_t m_architecture_id = AMD_DBGAPI_ARCHITECTURE_NONE;
};

} // namespace lldb_server
} // namespace lldb_private

#endif
