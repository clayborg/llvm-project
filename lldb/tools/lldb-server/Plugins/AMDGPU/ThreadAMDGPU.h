//===-- ThreadAMDGPU.h --------------------------------------- -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TOOLS_LLDB_SERVER_THREADAMDGPU_H
#define LLDB_TOOLS_LLDB_SERVER_THREADAMDGPU_H

#include "Plugins/Utils/Utils.h"
#include "RegisterContextAmdGpu.h"
#include "WaveAMDGPU.h"
#include "lldb/Host/common/NativeThreadProtocol.h"
#include "lldb/lldb-private-forward.h"
#include <amd-dbgapi/amd-dbgapi.h>
#include <memory>
#include <string>

namespace lldb_private {
namespace lldb_server {
class ProcessAMDGPU;
class WaveAMDGPU;

class NativeProcessLinux;

class ThreadAMDGPU : public NativeThreadProtocol {
  friend class ProcessAMDGPU;

public:
  ThreadAMDGPU(ProcessAMDGPU &process, lldb::tid_t tid,
               std::shared_ptr<WaveAMDGPU> wave, amd_dbgapi_lane_id_t lane_id);

  static std::unique_ptr<ThreadAMDGPU>
  CreateGPUShadowThread(ProcessAMDGPU &process);

  // NativeThreadProtocol Interface
  std::string GetName() override;

  lldb::StateType GetState() override;

  bool GetStopReason(ThreadStopInfo &stop_info,
                     std::string &description) override;

  void SetStopReason(lldb::StopReason reason) { m_wave->SetStopReason(reason); }

  void SetStopReason(lldb::StopReason reason, uint32_t signo) {
    m_wave->SetStopReason(reason, signo);
  }

  RegisterContextAmdGpu &GetRegisterContext() override {
    return m_reg_context;
  }

  Status SetWatchpoint(lldb::addr_t addr, size_t size, uint32_t watch_flags,
                       bool hardware) override;

  Status RemoveWatchpoint(lldb::addr_t addr) override;

  Status SetHardwareBreakpoint(lldb::addr_t addr, size_t size) override;

  Status RemoveHardwareBreakpoint(lldb::addr_t addr) override;

  bool GetIsActive() const override;

  /// Whether this lane reports a stop of its whole wave, such as a watchpoint
  /// hit that amd-dbgapi doesn't attribute to a lane. For a watchpoint hit,
  /// it's the lane that the latest resume named. Otherwise it's the lane that
  /// a thread-specific resume named if that lane is active, else the first
  /// active lane, else lane 0. ProcessAMDGPU::ChooseCurrentThread() selects
  /// this lane.
  bool ReportsWaveStop() const;

  ProcessAMDGPU &GetProcess();

  const ProcessAMDGPU &GetProcess() const;

  amd_dbgapi_wave_id_t GetDbgApiWaveID() const { return m_wave->GetWaveID(); }
  amd_dbgapi_lane_id_t GetDbgApiLaneID() const { return m_lane_id; }

  WaveAMDGPU *GetWave() const { return m_wave.get(); }

  bool IsShadowThread() const { return GetID() == AMDGPU_SHADOW_THREAD_ID; }

  static constexpr lldb::tid_t AMDGPU_SHADOW_THREAD_ID = 1;

private:
  // Member Variables
  // ProcessAMDGPU::Resume sets this for each lane. Only lanes asked to step
  // report the wave's trace stop.
  bool m_requested_step = false;
  RegisterContextAmdGpu m_reg_context;
  std::shared_ptr<WaveAMDGPU> m_wave;
  amd_dbgapi_lane_id_t m_lane_id;
};

using AMDGPUThreadRange = GPUThreadRange<ThreadAMDGPU>;
} // namespace lldb_server
} // namespace lldb_private

#endif // #ifndef LLDB_TOOLS_LLDB_SERVER_THREADAMDGPU_H
