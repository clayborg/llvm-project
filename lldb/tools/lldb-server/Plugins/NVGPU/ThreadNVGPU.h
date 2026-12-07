//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TOOLS_LLDB_SERVER_THREADNVGPU_H
#define LLDB_TOOLS_LLDB_SERVER_THREADNVGPU_H

#include "Plugins/Utils/Utils.h"
#include "RegisterContextNVGPU.h"
#include "forward-declarations.h"
#include "lldb/Host/common/NativeThreadProtocol.h"
#include "lldb/Utility/NVGPU/ThreadCoords.h"
#include "lldb/lldb-private-forward.h"
#include <optional>
#include <string>

namespace lldb_private::lldb_server {
/// This class represents a HW thread in a GPU.
class ThreadNVGPU : public NativeThreadProtocol {
public:
  ThreadNVGPU(ProcessNVGPU &gpu, const ThreadState *thread_state);

  ThreadNVGPU(ProcessNVGPU &gpu, const ThreadState *thread_state,
              lldb::tid_t tid);

  std::string GetName() override;

  lldb::StateType GetState() override;

  /// \return
  ///     False if, at a real GPU stop, the decoded active mask of this
  ///     thread's warp excludes the thread, and true otherwise, including
  ///     when activity is unknown.
  bool GetIsActive() const override;

  bool GetStopReason(ThreadStopInfo &stop_info,
                     std::string &description) override;

  std::optional<llvm::json::Value>
  GetExtendedInfo(const llvm::json::Value &args) override;

  RegisterContextNVGPU &GetRegisterContext() override { return m_reg_context; }

  Status SetWatchpoint(lldb::addr_t addr, size_t size, uint32_t watch_flags,
                       bool hardware) override {
    return Status::FromErrorString("unimplemented");
  }

  Status RemoveWatchpoint(lldb::addr_t addr) override {
    return Status::FromErrorString("unimplemented");
  }

  Status SetHardwareBreakpoint(lldb::addr_t addr, size_t size) override {
    return Status::FromErrorString("unimplemented");
  }

  Status RemoveHardwareBreakpoint(lldb::addr_t addr) override {
    return Status::FromErrorString("unimplemented");
  }

  /// Set the process-unique ID of this thread's warp.
  void SetSIMD(lldb::tid_t simd_id) { m_simd_id = simd_id; }

  /// \return the process that this thread belongs to.
  ProcessNVGPU &GetGPU();

  /// \return the process that this thread belongs to.
  const ProcessNVGPU &GetGPU() const;

  /// \return the ThreadState object associated with this thread. It might be
  /// null.
  const ThreadState *GetThreadState() const { return m_thread_state; }

  /// Return the current coordinates when the device snapshot and thread state
  /// are valid.
  std::optional<nvgpu::ThreadCoords> GetCurrentThreadCoords() const;

  /// Change the state of this thread and update its stop info accordingly.
  void SetStoppedByDynamicLoader();

  /// Change the state of this thread and update its stop info accordingly.
  void SetStoppedByException(const ExceptionInfo &exception_info);

  /// Set the thread to stopped state by a signal.
  void SetStoppedBySignal(int signo);

  /// Set the thread to stopped state.
  void SetStopped(lldb::StopReason reason = lldb::eStopReasonNone,
                  std::optional<llvm::StringRef> description = std::nullopt,
                  uint32_t signo = 0);

  /// Set the thread to stopped state by initialization.
  void SetStoppedByInitialization();

  /// Set the thread to stopped state by a breakpoint.
  void SetStoppedByBreakpoint();

  /// Set the thread to running state.
  void SetRunning();

  /// \return the stop reason of the thread.
  lldb::StopReason GetStopReason() const;

private:
  friend class ProcessNVGPU;

  /// Set the physical coordinates and thread index of the thread within its
  /// block.
  void SetThreadState(const ThreadState *thread_state) {
    m_thread_state = thread_state;
  }

  /// The current state of the thread.
  lldb::StateType m_state;

  /// The stop info of the thread.
  ThreadStopInfo m_stop_info;

  /// The textual description of the thread's stop reason.
  std::string m_stop_description;

  /// The register context of the thread.
  RegisterContextNVGPU m_reg_context;

  /// The raw state of this thread. It is null during initialization, as there
  /// are no threads yet.
  const ThreadState *m_thread_state = nullptr;
};

using NVGPUThreadRange = GPUThreadRange<ThreadNVGPU>;
} // namespace lldb_private::lldb_server

#endif // #ifndef LLDB_TOOLS_LLDB_SERVER_THREADNVGPU_H
