//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the declaration of the WaveAMDGPU class, which is used
/// to represent a wave on the GPU.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_TOOLS_LLDB_SERVER_WAVEAMDGPU_H
#define LLDB_TOOLS_LLDB_SERVER_WAVEAMDGPU_H

#include "lldb/Host/common/NativeThreadProtocol.h"
#include "lldb/lldb-enumerations.h"
#include <amd-dbgapi/amd-dbgapi.h>
#include <memory>
#include <signal.h>
#include <string>

namespace lldb_private {
namespace lldb_server {
class ProcessAMDGPU;

struct DbgApiWaveInfo {
  amd_dbgapi_wave_state_t state = AMD_DBGAPI_WAVE_STATE_RUN;
  amd_dbgapi_wave_stop_reasons_t stop_reason = AMD_DBGAPI_WAVE_STOP_REASON_NONE;
  amd_dbgapi_workgroup_id_t workgroup_id = AMD_DBGAPI_WORKGROUP_NONE;
  amd_dbgapi_dispatch_id_t dispatch_id = AMD_DBGAPI_DISPATCH_NONE;
  amd_dbgapi_queue_id_t queue_id = AMD_DBGAPI_QUEUE_NONE;
  amd_dbgapi_agent_id_t agent_id = AMD_DBGAPI_AGENT_NONE;
  amd_dbgapi_architecture_id_t architecture_id = AMD_DBGAPI_ARCHITECTURE_NONE;
  amd_dbgapi_global_address_t pc = 0;
  uint64_t exec_mask = 0;
  uint32_t workgroup_coord[3] = {0, 0, 0};
  uint32_t index_in_workgroup = 0;
  size_t num_lanes_supported = 0;
};

class WaveAMDGPU : public std::enable_shared_from_this<WaveAMDGPU> {
public:
  explicit WaveAMDGPU(amd_dbgapi_wave_id_t wave_id)
      : m_wave_id(wave_id), m_stop_info{} {
    ClearStopReason();
  }

  void
  AddThreadsToList(ProcessAMDGPU &process,
                   std::vector<std::unique_ptr<NativeThreadProtocol>> &threads);

  void SetDbgApiInfo(const DbgApiWaveInfo &wave_info);

  amd_dbgapi_wave_id_t GetWaveID() { return m_wave_id; }

  lldb::tid_t GetPreferredLaneThreadID() const {
    return m_preferred_lane_thread_id;
  }
  void SetPreferredLaneThreadID(lldb::tid_t tid) {
    m_preferred_lane_thread_id = tid;
  }

  /// Record the lane that a thread-specific action named in the latest resume
  /// of this wave, or LLDB_INVALID_THREAD_ID if no action named one.
  void SetResumedLaneThreadID(lldb::tid_t tid) {
    m_resumed_lane_thread_id = tid;
  }

  bool GetStopReason(ThreadStopInfo &stop_info, std::string &description) {
    stop_info = m_stop_info;
    description = m_stop_description;
    return true;
  }

  void SetStopReason(lldb::StopReason reason) {
    m_stop_info = {};
    m_stop_info.reason = reason;
    m_stop_description.clear();
  }

  void SetStopReason(lldb::StopReason reason, std::string description) {
    m_stop_info = {};
    m_stop_info.reason = reason;
    m_stop_description = description;
  }

  void SetStopReason(lldb::StopReason reason, uint32_t signo) {
    m_stop_info = {};
    m_stop_info.reason = reason;
    m_stop_info.signo = signo;
    m_stop_description.clear();
  }

  Status Resume(bool single_step);

  void ClearStopReason() { SetStopReason(lldb::eStopReasonNone); }

  uint64_t GetExecMask() const { return m_wave_info.exec_mask; }
  void SetExecMask(uint64_t exec_mask) { m_wave_info.exec_mask = exec_mask; }

  void UpdateStopReason(amd_dbgapi_wave_stop_reasons_t stop_reason);

  /// Report a watchpoint stop. LLDB finds the watchpoint from
  /// \a watched_addr, the address it asked to watch.
  void SetStoppedByWatchpoint(lldb::addr_t watched_addr) {
    SetStopReason(lldb::eStopReasonWatchpoint, std::to_string(watched_addr));
  }

  /// The thread of the lane that reports a stop of the whole wave: the lane a
  /// thread-specific resume named if it is active, else the first active lane,
  /// else the first lane. LLDB_INVALID_THREAD_ID if the wave has no threads.
  lldb::tid_t GetReportingLaneThreadID() const;

  /// The thread of the lane that reports a watchpoint hit of the wave. LLDB
  /// only takes a stop from a thread that it let run, so after a resume of one
  /// lane, that lane reports the hit even if it's inactive.
  lldb::tid_t GetWatchpointLaneThreadID() const {
    if (m_resumed_lane_thread_id != LLDB_INVALID_THREAD_ID)
      return m_resumed_lane_thread_id;
    return GetReportingLaneThreadID();
  }

private:
  amd_dbgapi_wave_id_t m_wave_id;
  // Logical lane preferred for reporting stops from this physical wave. A
  // thread-specific resume replaces it; a default all-thread resume preserves
  // it.
  lldb::tid_t m_preferred_lane_thread_id = LLDB_INVALID_THREAD_ID;
  // Logical lane that a thread-specific action named in the latest resume.
  lldb::tid_t m_resumed_lane_thread_id = LLDB_INVALID_THREAD_ID;
  // The lane threads of this wave: lane N's thread ID is
  // m_first_lane_thread_id + N.
  lldb::tid_t m_first_lane_thread_id = LLDB_INVALID_THREAD_ID;
  size_t m_num_lanes = 0;
  DbgApiWaveInfo m_wave_info;
  ThreadStopInfo m_stop_info;
  std::string m_stop_description;
};
} // namespace lldb_server
} // namespace lldb_private
#endif
