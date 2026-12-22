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
#include <map>
#include <optional>
#include <utility>
#include <variant>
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

  // Watchpoint functions. AMD GPU data watchpoints belong to the process: every
  // wave of the process, including waves created later, triggers them.
  std::optional<std::pair<uint32_t, uint32_t>>
  GetHardwareDebugSupportInfo() const override;

  Status SetWatchpoint(lldb::addr_t addr, size_t size, uint32_t watch_flags,
                       bool hardware) override;

  Status RemoveWatchpoint(lldb::addr_t addr) override;

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
  GetAuxvData() const override;

  Status GetLoadedModuleFileSpec(const char *module_path,
                                 FileSpec &file_spec) override;

  Status GetFileLoadAddress(const llvm::StringRef &file_name,
                            lldb::addr_t &load_addr) override;

  bool GetProcessInfo(ProcessInstanceInfo &info) override;

  std::optional<llvm::json::Value> GetKernelInfos() override;

  // Custom accessors
  void SetLaunchInfo(ProcessLaunchInfo &launch_info);

  std::optional<GPUDynamicLoaderResponse>
  GetGPUDynamicLoaderLibraryInfos(const GPUDynamicLoaderArgs &args) override;

  /// Called when the native process exits to exit the GPU process
  void HandleNativeProcessExit(const WaitStatus &exit_status);

  struct StopAllWaves {};
  struct DeferredResume {
    amd_dbgapi_wave_id_t wave_id;
    bool single_step;
  };
  using EventAction =
      std::variant<std::monostate, StopAllWaves, DeferredResume>;

  /// Handle one event. The caller must acknowledge it before acting on the
  /// result. An empty result requires no change to execution.
  [[nodiscard]] EventAction handleDebugEvent(amd_dbgapi_event_id_t eventId,
                                             amd_dbgapi_event_kind_t eventKind);
  Status ResumeWave(const DeferredResume &resume);

  /// Read the code object list. Returns false if it can't be read.
  bool UpdateCodeObjectList();

  /// Report the stop after the attach, once every wave has stopped.
  void DidStopWavesAfterAttach();

  /// Advance the asynchronous all-stop operation. Each call reconciles the
  /// live wave list, requests any running waves to stop, and checks whether
  /// all requested stop events have been processed. Returns false while the
  /// operation is still pending and true once every live wave is stopped.
  llvm::Expected<bool> AdvanceStopAllWaves();

  bool IsStoppingAllWaves() const { return m_stopping_all_waves; }
  bool IsInterruptPending() const { return m_interrupt_pending; }
  bool DidSteppingWaveExit() const { return m_stepping_wave_exited; }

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

  // A data watchpoint set in amd-dbgapi, which may cover a larger range than
  // the one LLDB asked for.
  struct DbgApiWatchpoint {
    amd_dbgapi_watchpoint_id_t id;
    size_t size;
  };

  // The data watchpoints, by the address LLDB asked to watch.
  std::map<lldb::addr_t, DbgApiWatchpoint> m_dbgapi_watchpoints;

  // True while memory accesses are precise: a wave waits for each access to
  // complete, so a watchpoint stops it right after the access.
  bool m_precise_memory = false;

  // Physical wave from the latest stop event awaiting current-thread
  // selection after its logical lane threads are refreshed.
  std::optional<amd_dbgapi_wave_id_t> m_pending_notification_wave_id;

  // What the latest resume asked of a wave whose stop request is outstanding.
  enum class AfterStop { StayStopped, Continue, Step };

  // Wave commands. ROCdbgapi ends every amd_dbgapi_wave_stop request and
  // every single step with exactly one event, either WAVE_STOP or
  // WAVE_COMMAND_TERMINATED if the wave exited first. The client must
  // remember which command was outstanding, because the wave id is
  // invalid by then.
  //
  // - A stop request is tracked in m_waves_pending_stop from the request
  //   until its event. It cannot be cancelled, so it survives Resume().
  // - If Resume() runs first, the entry records what that resume asked of
  //   the wave. A later WAVE_STOP with no reason of its own is
  //   acknowledged, then the wave is resumed, stepped or left stopped.
  // - A new all-stop, or any stop reason on the wave, takes the reply as
  //   a normal stop instead.
  // - A single step is tracked in m_stepping_waves until its event. If
  //   that event is WAVE_COMMAND_TERMINATED, the process stops and
  //   reports that the stepped wave exited.
  WaveIdMap<AfterStop> m_waves_pending_stop;
  WaveIdSet m_stepping_waves;
  bool m_stepping_wave_exited = false;

  // True while waiting for every live wave to stop.
  bool m_stopping_all_waves = false;

  // True while an interrupt-driven all-stop operation is pending.
  bool m_interrupt_pending = false;

  // Tracks whether dbgapi is currently preventing new waves from being
  // created.
  bool m_wave_creation_stopped = false;

  WaveAMDGPU &GetOrCreateWave(amd_dbgapi_wave_id_t wave_id);
  Status ResumeWave(WaveAMDGPU &wave, bool single_step);
  EventAction handleWaveStop(amd_dbgapi_event_id_t eventId);
  llvm::Error SetWaveCreationStopped(bool stopped);
  void UpdateWaveList();
  llvm::Expected<DbgApiClientMemoryPtr<amd_dbgapi_wave_id_t>>
  GetWaveList(size_t *count, amd_dbgapi_changed_t *changed);
  llvm::Expected<DbgApiWaveInfo> GetWaveInfo(amd_dbgapi_wave_id_t wave_id);
  void UpdateThreadListFromWaves();
  ThreadAMDGPU *FindThread(std::function<bool(ThreadAMDGPU &)> pred);
  lldb::tid_t ChooseCurrentThread();
  void UpdateCurrentThread();

  // Return the address LLDB asked to watch for a watchpoint that the stopped
  // wave triggered. A write anywhere in a block triggers every watchpoint on
  // that block, and amd-dbgapi doesn't say which address was written, so this
  // returns the first one: LLDB takes one watchpoint per stop.
  std::optional<lldb::addr_t>
  GetTriggeredWatchpointAddress(amd_dbgapi_wave_id_t wave_id);

  llvm::Error SetPreciseMemory(bool enable);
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
