//===-- ProcessAMDGPU.cpp --------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProcessAMDGPU.h"
#include "AmdDbgApiHelpers.h"
#include "Plugins/Utils/Utils.h"
#include "ThreadAMDGPU.h"

#include "LLDBServerPluginAMDGPU.h"
#include "Plugins/Process/gdb-remote/ProcessGDBRemoteLog.h"
#include "lldb/Host/ProcessLaunchInfo.h"
#include "lldb/Utility/AmdGpuAddressSpaces.h"
#include "lldb/Utility/AmdGpuCoreUtils.h"
#include "lldb/Utility/AmdGpuKernelInfo.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/ProcessInfo.h"
#include "lldb/Utility/State.h"
#include "lldb/Utility/Status.h"
#include "lldb/Utility/UnimplementedError.h"
#include "lldb/lldb-defines.h"
#include "lldb/lldb-private-enumerations.h"
#include "lldb/lldb-types.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"

#include <amd-dbgapi/amd-dbgapi.h>
#include <cinttypes>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::lldb_server;
using namespace lldb_private::process_gdb_remote;

ProcessAMDGPU::ProcessAMDGPU(lldb::pid_t pid, NativeDelegate &delegate,
                             LLDBServerPluginAMDGPU *plugin,
                             amd_dbgapi_architecture_id_t architecture_id)
    : NativeProcessProtocol(pid, -1, delegate), m_debugger(plugin),
      m_architecture_id(architecture_id) {
  m_state = eStateStopped;
}

Status ProcessAMDGPU::ResumeWave(WaveAMDGPU &wave, bool single_step) {
  Status status = wave.Resume(single_step);
  if (status.Success() && single_step)
    m_stepping_waves.insert(wave.GetWaveID());
  return status;
}

Status ProcessAMDGPU::ResumeWave(const DeferredResume &resume) {
  return ResumeWave(GetOrCreateWave(resume.wave_id), resume.single_step);
}

Status ProcessAMDGPU::Resume(const ResumeActionList &resume_actions) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "pid {0}", GetID());

  // A resume abandons the all-stop, but cannot cancel outstanding requests.
  const bool partial_stop = m_stopping_all_waves;
  m_stopping_all_waves = false;
  for (auto &pending : m_waves_pending_stop)
    pending.second = AfterStop::StayStopped;
  m_interrupt_pending = false;
  m_stepping_wave_exited = false;

  // Without precise memory, a wave keeps running after a store until the store
  // completes, so a watchpoint stop lands a few instructions later, possibly
  // after the wave's active lanes changed.
  if (llvm::Error err = SetPreciseMemory(!m_dbgapi_watchpoints.empty()))
    LLDB_LOG_ERROR(log, std::move(err), "Failed to set memory precision: {0}");

  if (llvm::Error error = SetWaveCreationStopped(false))
    return Status::FromError(std::move(error));

  NotifyTracersProcessWillResume();

  struct WaveResumeAction {
    lldb::StateType resume_state = eStateInvalid;
    amd_dbgapi_lane_id_t preferred_lane = AMD_DBGAPI_LANE_NONE;
    std::vector<ThreadAMDGPU *> lanes;
    // Lanes that LLDB didn't ask to run. They run anyway if the wave resumes.
    std::vector<ThreadAMDGPU *> suspended_lanes;
  };

  std::unordered_map<WaveAMDGPU *, WaveResumeAction> wave_actions;
  wave_actions.reserve(m_threads.size());
  bool had_resume_action = false;

  // LLDB models every GPU lane as a thread because that is the granularity the
  // user selects, inspects, and steps in the UI. The dbgapi control operation
  // is coarser: a resume request applies to the whole wave. Build one physical
  // resume request per wave from the logical lane requests before calling into
  // dbgapi.
  for (const auto &thread : m_threads) {
    assert(thread && "thread list should not contain NULL threads");
    ThreadAMDGPU *gpu_thread = static_cast<ThreadAMDGPU *>(thread.get());

    const ResumeAction *const action =
        resume_actions.GetActionForThread(thread->GetID(), true);
    const bool is_thread_specific_action =
        action && action->tid != LLDB_INVALID_THREAD_ID;

    // The shadow thread has no backing wave. After a step it can coexist
    // with suspended lanes, so preserve any action already seen for them.
    if (gpu_thread->IsShadowThread()) {
      if (action &&
          (action->state == eStateRunning || action->state == eStateStepping))
        had_resume_action = true;
      continue;
    }

    WaveResumeAction &wave_action = wave_actions[gpu_thread->GetWave()];
    wave_action.lanes.push_back(gpu_thread);
    gpu_thread->SetImplicitlyResumed(false);
    gpu_thread->m_requested_step = action && action->state == eStateStepping;

    if (action == nullptr) {
      LLDB_LOG(log, "no action specified for pid {0} tid {1}", GetID(),
               thread->GetID());
      wave_action.suspended_lanes.push_back(gpu_thread);
      continue;
    }

    LLDB_LOG(log, "processing resume action state {0} for pid {1} tid {2}",
             action->state, GetID(), thread->GetID());

    switch (action->state) {
    case eStateStepping:
    case eStateRunning: {
      had_resume_action = true;

      // Remember which logical lane caused this physical wave operation. Only
      // thread-specific actions identify a preferred lane, and an explicit
      // step takes precedence over an explicit run for the same wave.
      if (is_thread_specific_action &&
          (wave_action.preferred_lane == AMD_DBGAPI_LANE_NONE ||
           (action->state == eStateStepping &&
            wave_action.resume_state != eStateStepping)))
        wave_action.preferred_lane = gpu_thread->GetDbgApiLaneID();

      // Several lane threads can map to the same wave. If LLDB asks to step one
      // lane while continuing another lane in that wave, the physical operation
      // must be single-step: issuing a normal resume would overrun the user's
      // selected step.
      if (wave_action.resume_state == eStateInvalid) {
        wave_action.resume_state = action->state;
      } else if (wave_action.resume_state != action->state) {
        LLDB_LOG(log,
                 "coalescing conflicting resume actions for wave {0}: "
                 "existing state {1}, new state {2}",
                 gpu_thread->GetDbgApiWaveID().handle,
                 StateAsCString(wave_action.resume_state),
                 StateAsCString(action->state));

        if (action->state == eStateStepping)
          wave_action.resume_state = eStateStepping;
      }
      break;
    }

    case eStateSuspended:
    case eStateStopped:
      // These lane states do not request execution. Other lanes in the same
      // wave may still cause the wave to resume.
      wave_action.suspended_lanes.push_back(gpu_thread);
      break;

    default:
      return Status::FromErrorStringWithFormat(
          "NativeProcessLinux::%s (): unexpected state %s specified "
          "for pid %" PRIu64 ", tid %" PRIu64,
          __FUNCTION__, StateAsCString(action->state), GetID(),
          thread->GetID());
    }
  }

  // Apply the coalesced actions to each physical wave once. Register values for
  // all lanes in a resumed wave are invalidated because any lane-visible state
  // may have changed after the wave executes.
  for (auto &item : wave_actions) {
    WaveAMDGPU *wave = item.first;
    WaveResumeAction &wave_action = item.second;
    if (wave_action.resume_state != eStateStepping &&
        wave_action.resume_state != eStateRunning)
      continue;

    const bool single_step = wave_action.resume_state == eStateStepping;
    const amd_dbgapi_wave_id_t id = wave->GetWaveID();
    auto pending = m_waves_pending_stop.find(id);
    if (pending != m_waves_pending_stop.end()) {
      // ROCdbgapi requires us to acknowledge WAVE_STOP before resuming.
      pending->second = single_step ? AfterStop::Step : AfterStop::Continue;
    } else {
      // After a partial stop a wave may still be running or have exited.
      // Neither needs another continue.
      if (partial_stop && !single_step) {
        amd_dbgapi_wave_state_t state;
        amd_dbgapi_status_t status = amd_dbgapi_wave_get_info(
            id, AMD_DBGAPI_WAVE_INFO_STATE, sizeof(state), &state);
        if (status == AMD_DBGAPI_STATUS_ERROR_INVALID_WAVE_ID ||
            (status == AMD_DBGAPI_STATUS_SUCCESS &&
             state != AMD_DBGAPI_WAVE_STATE_STOP))
          continue;
      }
      if (Status error = ResumeWave(*wave, single_step); error.Fail())
        return Status::FromErrorStringWithFormat(
            "ProcessAMDGPU::%s: failed to resume wave "
            "for pid %" PRIu64 ", tid %" PRIu64 ", error = %s",
            __FUNCTION__, GetID(), id.handle, error.AsCString());
    }

    wave->SetResumedLane(wave_action.preferred_lane);
    // Even a single step advances the wave. Let LLDB discard old stop reasons
    // for the lanes it suspended.
    for (ThreadAMDGPU *lane : wave_action.suspended_lanes)
      lane->SetImplicitlyResumed(true);
    for (ThreadAMDGPU *lane : wave_action.lanes)
      lane->GetRegisterContext().InvalidateAllRegisters();
  }

  if (had_resume_action)
    SetState(StateType::eStateRunning, true);
  return Status();
}

Status ProcessAMDGPU::Halt() {
  if (!IsRunning())
    return Status();

  const bool initial_interrupt = m_interrupt_pending && !m_stopping_all_waves;
  llvm::Expected<bool> all_waves_stopped = AdvanceStopAllWaves();
  if (!all_waves_stopped) {
    // During a loader update LLDB may interrupt the GPU to set a breakpoint.
    // An error reply would close the GPU connection.
    if (initial_interrupt && !m_debugger->HasPendingLoaderUpdate()) {
      m_interrupt_pending = false;
      return Status::FromError(all_waves_stopped.takeError());
    }

    // Preserve the original stop instead of waiting indefinitely after an
    // error. Some waves may still be running in this fallback case.
    m_stopping_all_waves = true;
    LLDB_LOG_ERROR(GetLog(GDBRLog::Plugin), all_waves_stopped.takeError(),
                   "Failed to stop all GPU waves: {0}");
  } else if (!*all_waves_stopped) {
    return Status();
  }

  UpdateThreads();
  SetState(StateType::eStateStopped, true);
  return Status();
}

Status ProcessAMDGPU::Detach() {
  m_debugger->FinishLoaderBreakpoint();

  // Detaching from the AMD debug library resumes every stopped wave, as
  // ROCgdb's detach does. The native process stays under the debugger.
  if (llvm::Error err = RunAmdDbgApiCommand(
          [&] { return amd_dbgapi_process_detach(GetDbgApiProcessID()); }))
    return Status::FromError(std::move(err));
  m_debugger->GpuProcessDidDetach();
  SetState(StateType::eStateDetached, true);
  return Status();
}

/// Sends a process a UNIX signal \a signal.
///
/// \return
///     Returns an error object.
Status ProcessAMDGPU::Signal(int signo) {
  return Status::FromErrorString("unimplemented");
}

/// Tells a process to interrupt all operations as if by a Ctrl-C.
///
/// The default implementation will send a local host's equivalent of
/// a SIGSTOP to the process via the NativeProcessProtocol::Signal()
/// operation.
///
/// \return
///     Returns an error object.
Status ProcessAMDGPU::Interrupt() {
  if (!IsRunning() || m_interrupt_pending)
    return Status();

  m_interrupt_pending = true;
  return Halt();
}

Status ProcessAMDGPU::Kill() { return Status(); }

std::optional<llvm::json::Value> ProcessAMDGPU::GetKernelInfos() {
  return amdgpu::GetKernelInfos(GetDbgApiProcessID());
}

Status ProcessAMDGPU::ReadMemory(const ProcessAddress &process_addr, void *buf,
                                 size_t size, size_t &bytes_read) {
  const lldb::addr_t addr = process_addr.GetValue();
  if (process_addr.IsInDefaultAddressSpace()) {
    // Prefer dbgapi: unlike the host process, it can access GPU memory while
    // the host process is running.
    amd_dbgapi_size_t dbgapi_size = size;
    llvm::Error err = RunAmdDbgApiCommand([&] {
      return amd_dbgapi_read_memory(
          GetDbgApiProcessID(), AMD_DBGAPI_WAVE_NONE, AMD_DBGAPI_LANE_NONE,
          AMD_DBGAPI_ADDRESS_SPACE_GLOBAL, addr, &dbgapi_size, buf);
    });
    if (!err) {
      bytes_read = dbgapi_size;
      return Status();
    }
    LLDB_LOG_ERROR(GetLog(GDBRLog::Plugin), std::move(err),
                   "dbgapi read at {1:x} failed, using host process: {0}",
                   addr);

    NativeProcessProtocol *native_process = m_debugger->GetNativeProcess();
    if (!native_process)
      return Status::FromErrorString("native process is unavailable");
    return native_process->ReadMemory(process_addr, buf, size, bytes_read);
  }

  // A thread-specific address space is read as the thread's wave and lane see
  // it.
  NativeThreadProtocol *thread = nullptr;
  if (std::optional<lldb::tid_t> tid = process_addr.GetThreadID()) {
    thread = GetThreadByID(*tid);
    if (!thread)
      return Status::FromErrorStringWithFormat("invalid thread ID 0x%" PRIx64,
                                               *tid);
  }

  // Convert dwarf address space to debug api address space.
  amd_dbgapi_address_space_id_t address_space_id;
  if (llvm::Error err = RunAmdDbgApiCommand([&] {
        return amd_dbgapi_dwarf_address_space_to_address_space(
            m_architecture_id, process_addr.GetAddressSpace(),
            &address_space_id);
      }))
    return Status::FromError(std::move(err));

  // Grab the process, wave, and lane ids if available.
  ThreadAMDGPU *amd_thread = static_cast<ThreadAMDGPU *>(thread);
  amd_dbgapi_process_id_t process_id = GetDbgApiProcessID();
  amd_dbgapi_wave_id_t wave_id =
      amd_thread ? amd_thread->GetDbgApiWaveID() : AMD_DBGAPI_WAVE_NONE;
  amd_dbgapi_lane_id_t lane_id =
      amd_thread ? amd_thread->GetDbgApiLaneID() : AMD_DBGAPI_LANE_NONE;

  // Do the actual read memory.
  if (llvm::Error err = RunAmdDbgApiCommand([&] {
        return amd_dbgapi_read_memory(process_id, wave_id, lane_id,
                                      address_space_id, addr, &size, buf);
      }))
    return Status::FromError(std::move(err));

  bytes_read = size;
  return Status();
}

Status ProcessAMDGPU::WriteMemory(lldb::addr_t addr, const void *buf,
                                  size_t size, size_t &bytes_written) {
  // See ReadMemory.
  amd_dbgapi_size_t dbgapi_size = size;
  llvm::Error err = RunAmdDbgApiCommand([&] {
    return amd_dbgapi_write_memory(
        GetDbgApiProcessID(), AMD_DBGAPI_WAVE_NONE, AMD_DBGAPI_LANE_NONE,
        AMD_DBGAPI_ADDRESS_SPACE_GLOBAL, addr, &dbgapi_size, buf);
  });
  if (!err) {
    bytes_written = dbgapi_size;
    return Status();
  }
  LLDB_LOG_ERROR(GetLog(GDBRLog::Plugin), std::move(err),
                 "dbgapi write at {1:x} failed, using host process: {0}", addr);

  NativeProcessProtocol *native_process = m_debugger->GetNativeProcess();
  if (!native_process)
    return Status::FromErrorString("native process is unavailable");
  return native_process->WriteMemory(addr, buf, size, bytes_written);
}

std::vector<AddressSpaceInfo> ProcessAMDGPU::GetAddressSpaces() {
  std::vector<AddressSpaceInfo> address_spaces;

  // Pointers without an address space hold generic (flat) addresses.
  address_spaces.push_back({"generic", (uint64_t)DW_ASPACE_AMDGPU::generic,
                            /*is_thread_specific=*/true,
                            /*flat_aperture=*/std::nullopt,
                            /*is_pointee_default=*/true});
  address_spaces.push_back({"region", (uint64_t)DW_ASPACE_AMDGPU::region,
                            /*is_thread_specific=*/false,
                            /*flat_aperture=*/std::nullopt,
                            /*is_pointee_default=*/false,
                            /*null_address=*/g_amdgpu_null_address_32});
  address_spaces.push_back({"local", (uint64_t)DW_ASPACE_AMDGPU::local,
                            /*is_thread_specific=*/true,
                            /*flat_aperture=*/std::nullopt,
                            /*is_pointee_default=*/false,
                            /*null_address=*/g_amdgpu_null_address_32});
  address_spaces.push_back({"private_lane",
                            (uint64_t)DW_ASPACE_AMDGPU::private_lane,
                            /*is_thread_specific=*/true,
                            /*flat_aperture=*/std::nullopt,
                            /*is_pointee_default=*/false,
                            /*null_address=*/g_amdgpu_null_address_32});
  address_spaces.push_back({"private_wave",
                            (uint64_t)DW_ASPACE_AMDGPU::private_wave,
                            /*is_thread_specific=*/true,
                            /*flat_aperture=*/std::nullopt,
                            /*is_pointee_default=*/false,
                            /*null_address=*/g_amdgpu_null_address_32});

  return address_spaces;
}

lldb::addr_t ProcessAMDGPU::GetSharedLibraryInfoAddress() {
  return LLDB_INVALID_ADDRESS;
}

ThreadAMDGPU *
ProcessAMDGPU::FindThread(std::function<bool(ThreadAMDGPU &)> pred) {
  ThreadAMDGPU *found = nullptr;
  ForEachThread([&found, &pred](ThreadAMDGPU &thread) {
    if (pred(thread)) {
      found = &thread;
      return IterationAction::Stop;
    }
    return IterationAction::Continue;
  });
  return found;
}

void ProcessAMDGPU::ForEachThread(
    std::function<lldb_private::IterationAction(ThreadAMDGPU &)> const
        &callback) {
  std::lock_guard<std::recursive_mutex> guard(m_threads_mutex);
  for (ThreadAMDGPU &thread : AMDGPUThreadRange(m_threads)) {
    if (callback(thread) == IterationAction::Stop)
      break;
  }
}

// Select which thread should be considered the "current thread" in the process.
lldb::tid_t ProcessAMDGPU::ChooseCurrentThread() {
  // Helper to find the first thread with a valid stop reason.
  auto GetFirstThreadWithValidStopReason = [this]() {
    return FindThread(
        [](ThreadAMDGPU &thread) { return thread.HasValidStopReason(); });
  };

  // Return an invalid id when there are no threads.
  if (m_threads.empty())
    return LLDB_INVALID_THREAD_ID;

  // A WAVE_STOP event identifies the physical wave, while LLDB exposes its
  // lanes as threads. Select the lane that reports the stop of that wave.
  if (m_pending_notification_wave_id)
    if (ThreadAMDGPU *reporting_thread =
            FindThread([this](ThreadAMDGPU &thread) {
              return !thread.IsShadowThread() &&
                     thread.GetDbgApiWaveID().handle ==
                         m_pending_notification_wave_id->handle &&
                     thread.ReportsWaveStop();
            }))
      return reporting_thread->GetID();

  // A thread-list refresh not associated with a resolvable WAVE_STOP has no
  // newly stopped wave to prefer. Preserve a useful existing selection or
  // recover one from the current thread list.
  ThreadAMDGPU *current_thread = GetCurrentThreadAMDGPU();
  if (current_thread && current_thread->HasValidStopReason())
    return current_thread->GetID();

  // Otherwise, look for a thread with a valid stop reason.
  if (ThreadAMDGPU *stopped_thread = GetFirstThreadWithValidStopReason())
    return stopped_thread->GetID();

  // If there are no stopped threads then just return the
  // current thread if it exists otherwise choose the first stopped thread.
  return current_thread ? current_thread->GetID() : m_threads.front()->GetID();
}

size_t ProcessAMDGPU::UpdateThreads() {
  UpdateThreadListFromWaves();
  // If no wave reported a new stop, the remaining lanes may still be
  // suspended at a breakpoint. Report the step on a separate thread so
  // LLDB observes the exit without consuming those lanes' stop reasons.
  if (m_threads.empty() ||
      (m_stepping_wave_exited && !m_pending_notification_wave_id)) {
    m_threads.push_back(ThreadAMDGPU::CreateGPUShadowThread(*this));
    SetCurrentThreadID(ThreadAMDGPU::AMDGPU_SHADOW_THREAD_ID);
  } else {
    SetCurrentThreadID(ChooseCurrentThread());
  }
  m_pending_notification_wave_id.reset();
  return m_threads.size();
}

const ArchSpec &ProcessAMDGPU::GetArchitecture() const {
  // Query the subtype from the dbgapi.
  uint32_t cpu_subtype = 0;
  amd_dbgapi_status_t status = amd_dbgapi_architecture_get_info(
      m_architecture_id, AMD_DBGAPI_ARCHITECTURE_INFO_ELF_AMDGPU_MACHINE,
      sizeof(cpu_subtype), &cpu_subtype);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin),
              "amd_dbgapi_architecture_get_info failed: %d", status);
  }

  m_arch = ArchSpec(eArchTypeELF, llvm::ELF::EM_AMDGPU, cpu_subtype);
  m_arch.MergeFrom(ArchSpec("amdgcn-amd-amdhsa"));
  return m_arch;
}

// Breakpoint functions
Status ProcessAMDGPU::SetBreakpoint(lldb::addr_t addr, uint32_t size,
                                    bool hardware) {
  if (hardware)
    return Status::FromErrorString("hardware breakpoints are not supported");

  return SetSoftwareBreakpoint(addr, size);
}

Status ProcessAMDGPU::RemoveBreakpoint(lldb::addr_t addr, bool hardware) {
  return NativeProcessProtocol::RemoveBreakpoint(addr, hardware);
}

// Watchpoint functions
std::optional<std::pair<uint32_t, uint32_t>>
ProcessAMDGPU::GetHardwareDebugSupportInfo() const {
  size_t num_watchpoints = 0;
  if (llvm::Error err = RunAmdDbgApiCommand([&] {
        return amd_dbgapi_process_get_info(
            GetDbgApiProcessID(), AMD_DBGAPI_PROCESS_INFO_WATCHPOINT_COUNT,
            sizeof(num_watchpoints), &num_watchpoints);
      })) {
    LLDB_LOG_ERROR(GetLog(GDBRLog::Plugin), std::move(err),
                   "Failed to get the number of watchpoints: {0}");
    return std::nullopt;
  }
  // SetBreakpoint() doesn't support hardware breakpoints.
  return std::make_pair(0u, static_cast<uint32_t>(num_watchpoints));
}

Status ProcessAMDGPU::SetWatchpoint(lldb::addr_t addr, size_t size,
                                    uint32_t watch_flags, bool hardware) {
  // Only writes: a GPU watchpoint covers a whole block of memory, and a read
  // elsewhere in the block can't be told from a read of the watched bytes
  // because it changes no value. Reads by atomic instructions aren't loads
  // either.
  if (watch_flags != lldb::eWatchpointKindWrite)
    return Status::FromErrorString("only write watchpoints are supported");

  // Target::CreateWatchpoint() sends the same request again when it reuses an
  // identical watchpoint, which must keep working.
  if (auto it = m_dbgapi_watchpoints.find(addr);
      it != m_dbgapi_watchpoints.end()) {
    if (it->second.size == size)
      return Status();
    return Status::FromErrorStringWithFormat(
        "a watchpoint is already set at 0x%" PRIx64, addr);
  }

  // LLDB splits watchpoints into naturally aligned 1, 2, 4 or 8 byte
  // ranges, each of which fits in one GPU watchpoint block.
  uint8_t bytes[8];
  if (!llvm::isPowerOf2_64(size) || size > sizeof(bytes) || addr % size != 0)
    return Status::FromErrorString("unsupported watchpoint size or alignment");

  // An amd-dbgapi watchpoint watches global memory, but a Z2 packet carries no
  // address space. Refuse a range that isn't global memory, such as the offset
  // of a variable in private or local memory, or a generic address in their
  // apertures, rather than watch the global memory with that address.
  amd_dbgapi_size_t bytes_read = size;
  llvm::Error read_err = RunAmdDbgApiCommand([&] {
    return amd_dbgapi_read_memory(
        GetDbgApiProcessID(), AMD_DBGAPI_WAVE_NONE, AMD_DBGAPI_LANE_NONE,
        AMD_DBGAPI_ADDRESS_SPACE_GLOBAL, addr, &bytes_read, bytes);
  });
  if (read_err || bytes_read != size) {
    LLDB_LOG_ERROR(GetLog(GDBRLog::Plugin), std::move(read_err), "{0}");
    return Status::FromErrorStringWithFormat("[0x%" PRIx64 ", 0x%" PRIx64
                                             ") isn't global memory",
                                             addr, addr + size);
  }

  amd_dbgapi_watchpoint_id_t watchpoint_id;
  if (llvm::Error err = RunAmdDbgApiCommand([&] {
        return amd_dbgapi_set_watchpoint(
            GetDbgApiProcessID(), addr, size,
            AMD_DBGAPI_WATCHPOINT_KIND_STORE_AND_RMW, &watchpoint_id);
      }))
    return Status::FromError(std::move(err));

  m_dbgapi_watchpoints[addr] = {watchpoint_id, size};
  return Status();
}

Status ProcessAMDGPU::RemoveWatchpoint(lldb::addr_t addr) {
  auto it = m_dbgapi_watchpoints.find(addr);
  if (it == m_dbgapi_watchpoints.end())
    return Status::FromErrorStringWithFormat(
        "no watchpoint is set at 0x%" PRIx64, addr);
  if (llvm::Error err = RunAmdDbgApiCommand(
          [&] { return amd_dbgapi_remove_watchpoint(it->second.id); }))
    return Status::FromError(std::move(err));
  m_dbgapi_watchpoints.erase(it);
  return Status();
}

llvm::Error ProcessAMDGPU::SetPreciseMemory(bool enable) {
  if (m_precise_memory == enable)
    return llvm::Error::success();
  if (llvm::Error err = RunAmdDbgApiCommand([&] {
        return amd_dbgapi_set_memory_precision(
            GetDbgApiProcessID(), enable ? AMD_DBGAPI_MEMORY_PRECISION_PRECISE
                                         : AMD_DBGAPI_MEMORY_PRECISION_NONE);
      }))
    return err;
  m_precise_memory = enable;
  return llvm::Error::success();
}

llvm::Expected<llvm::ArrayRef<uint8_t>>
ProcessAMDGPU::GetSoftwareBreakpointTrapOpcode(size_t) {
  if (!m_breakpoint_trap_opcode.empty())
    return llvm::ArrayRef<uint8_t>(m_breakpoint_trap_opcode);

  const uint8_t *bp_instruction = nullptr;
  amd_dbgapi_status_t status = amd_dbgapi_architecture_get_info(
      m_architecture_id, AMD_DBGAPI_ARCHITECTURE_INFO_BREAKPOINT_INSTRUCTION,
      sizeof(bp_instruction), &bp_instruction);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    return llvm::createStringError(
        "AMD_DBGAPI_ARCHITECTURE_INFO_BREAKPOINT_INSTRUCTION failed");

  size_t bp_size = 0;
  status = amd_dbgapi_architecture_get_info(
      m_architecture_id,
      AMD_DBGAPI_ARCHITECTURE_INFO_BREAKPOINT_INSTRUCTION_SIZE, sizeof(bp_size),
      &bp_size);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    return llvm::createStringError(
        "AMD_DBGAPI_ARCHITECTURE_INFO_BREAKPOINT_INSTRUCTION_SIZE failed");

  m_breakpoint_trap_opcode.assign(bp_instruction, bp_instruction + bp_size);
  return llvm::ArrayRef<uint8_t>(m_breakpoint_trap_opcode);
}

llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
ProcessAMDGPU::GetAuxvData() const {
  return nullptr; // TODO: try to return
                  // llvm::make_error<UnimplementedError>();
}

Status ProcessAMDGPU::GetLoadedModuleFileSpec(const char *module_path,
                                              FileSpec &file_spec) {
  return Status::FromErrorString("unimplemented");
}

Status ProcessAMDGPU::GetFileLoadAddress(const llvm::StringRef &file_name,
                                         lldb::addr_t &load_addr) {
  return Status::FromErrorString("unimplemented");
}

void ProcessAMDGPU::SetLaunchInfo(ProcessLaunchInfo &launch_info) {
  static_cast<ProcessInfo &>(m_process_info) =
      static_cast<ProcessInfo &>(launch_info);
}

void ProcessAMDGPU::HandleNativeProcessExit(const WaitStatus &exit_status) {
  // Set our exit status to match the native process and notify delegates
  SetExitStatus(exit_status, true);
}

bool ProcessAMDGPU::GetProcessInfo(ProcessInstanceInfo &proc_info) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "ProcessAMDGPU::%s() entered", __FUNCTION__);
  m_process_info.SetProcessID(m_pid);
  m_process_info.SetArchitecture(GetArchitecture());
  proc_info = m_process_info;
  return true;
}

std::optional<GPUDynamicLoaderResponse>
ProcessAMDGPU::GetGPUDynamicLoaderLibraryInfos(
    const GPUDynamicLoaderArgs &args) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "ProcessAMDGPU::%s() entered", __FUNCTION__);

  GPUDynamicLoaderResponse response;

  llvm::iterator_range<GpuModuleManager::CodeObjectList::const_iterator>
      code_objects = args.full ? m_gpu_module_manager.GetLoadedCodeObjects()
                               : m_gpu_module_manager.GetChangedCodeObjects();

  LLDB_LOGF(log, "ProcessAMDGPU::%s() found %zu GPU modules", __FUNCTION__,
            std::distance(code_objects.begin(), code_objects.end()));

  for (const GpuModuleManager::CodeObject &code_object : code_objects) {
    // Use the shared ParseLibraryInfo function
    AmdGpuCodeObject amd_code_object(code_object.uri, code_object.load_address,
                                     code_object.IsLoaded());
    if (auto lib_info = ParseLibraryInfo(amd_code_object)) {
      LLDB_LOGF(
          log,
          "ProcessAMDGPU::%s() %s library: path=%s, load_addr=0x%" PRIx64
          ", native_memory_address=%" PRIu64 ", native_memory_size=%" PRIu64
          ", file_offset=%" PRIu64 ", file_size=%" PRIu64,
          __FUNCTION__, lib_info->load ? "load" : "unload",
          lib_info->pathname.c_str(), lib_info->load_address.value_or(0),
          lib_info->native_memory_address.value_or(0),
          lib_info->native_memory_size.value_or(0),
          lib_info->file_offset.value_or(0), lib_info->file_size.value_or(0));
      response.library_infos.push_back(*lib_info);
    } else {
      LLDB_LOGF(log, "ProcessAMDGPU::%s() failed to parse module path \"%s\"",
                __FUNCTION__, code_object.uri.c_str());
    }
  }

  // We have reported all changes to lldb so clear the list
  // to accumulate only the new changes.
  m_gpu_module_manager.ClearChangedObjectList();

  return response;
}

llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
ProcessManagerAMDGPU::Launch(
    ProcessLaunchInfo &launch_info,
    NativeProcessProtocol::NativeDelegate &native_delegate) {
  lldb::pid_t pid = launch_info.GetProcessID();
  auto proc_up = std::make_unique<ProcessAMDGPU>(pid, native_delegate,
                                                 m_debugger, m_architecture_id);
  proc_up->SetLaunchInfo(launch_info);
  return proc_up;
}

llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
ProcessManagerAMDGPU::Attach(
    lldb::pid_t pid, NativeProcessProtocol::NativeDelegate &native_delegate) {
  return llvm::createStringError("Unimplemented function");
}

ProcessAMDGPU::EventAction
ProcessAMDGPU::handleWaveStop(amd_dbgapi_event_id_t eventId) {
  amd_dbgapi_wave_id_t wave_id;
  auto status = amd_dbgapi_event_get_info(eventId, AMD_DBGAPI_EVENT_INFO_WAVE,
                                          sizeof(wave_id), &wave_id);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "amd_dbgapi_event_get_info failed: %d",
              status);
    return StopAllWaves{};
  }
  m_stepping_waves.erase(wave_id);
  auto pending = m_waves_pending_stop.extract(wave_id);
  amd_dbgapi_wave_stop_reasons_t stop_reason;
  status = amd_dbgapi_wave_get_info(wave_id, AMD_DBGAPI_WAVE_INFO_STOP_REASON,
                                    sizeof(stop_reason), &stop_reason);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "amd_dbgapi_wave_get_info failed: %d",
              status);
    return StopAllWaves{};
  }

  // A late reply with no reason of its own belongs to the old all-stop.
  // A breakpoint, exception or a new all-stop still needs the wave stopped.
  if (pending && !m_stopping_all_waves && IsRunning() &&
      stop_reason == AMD_DBGAPI_WAVE_STOP_REASON_NONE) {
    if (pending.mapped() == AfterStop::Continue ||
        pending.mapped() == AfterStop::Step)
      return DeferredResume{wave_id, pending.mapped() == AfterStop::Step};
    return {};
  }

  if ((stop_reason & AMD_DBGAPI_WAVE_STOP_REASON_BREAKPOINT) != 0) {
    uint64_t pc;
    status = amd_dbgapi_wave_get_info(wave_id, AMD_DBGAPI_WAVE_INFO_PC,
                                      sizeof(pc), &pc);
    if (status != AMD_DBGAPI_STATUS_SUCCESS) {
      LLDB_LOGF(GetLog(GDBRLog::Plugin), "amd_dbgapi_wave_get_info failed: %d",
                status);
      exit(-1);
    }
    llvm::Expected<llvm::ArrayRef<uint8_t>> breakpoint_opcode =
        GetSoftwareBreakpointTrapOpcode(/*size_hint=*/0);
    if (!breakpoint_opcode) {
      std::string error = llvm::toString(breakpoint_opcode.takeError());
      LLDB_LOGF(GetLog(GDBRLog::Plugin),
                "GetSoftwareBreakpointTrapOpcode failed: %s", error.c_str());
      exit(-1);
    }
    pc -= breakpoint_opcode->size();
    amd_dbgapi_register_id_t pc_register_id;
    status = amd_dbgapi_architecture_get_info(
        m_architecture_id, AMD_DBGAPI_ARCHITECTURE_INFO_PC_REGISTER,
        sizeof(pc_register_id), &pc_register_id);
    if (status != AMD_DBGAPI_STATUS_SUCCESS) {
      LLDB_LOGF(GetLog(GDBRLog::Plugin),
                "amd_dbgapi_architecture_get_info failed: %d", status);
      exit(-1);
    }
    status =
        amd_dbgapi_write_register(wave_id, pc_register_id, 0, sizeof(pc), &pc);
    if (status != AMD_DBGAPI_STATUS_SUCCESS) {
      LLDB_LOGF(GetLog(GDBRLog::Plugin), "amd_dbgapi_write_register failed: %d",
                status);
      exit(-1);
    }
    LLDB_LOGF(GetLog(GDBRLog::Plugin),
              "Wave stopped due to breakpoint at: 0x%" PRIx64
              " with wave id: %" PRIu64 " "
              "event id: %" PRIu64,
              pc, wave_id.handle, eventId.handle);
  } else {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "Wave stopped due to reason: %d",
              stop_reason);
  }

  uint64_t exec_mask;
  status = amd_dbgapi_wave_get_info(wave_id, AMD_DBGAPI_WAVE_INFO_EXEC_MASK,
                                    sizeof(exec_mask), &exec_mask);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "amd_dbgapi_wave_get_info failed: %d",
              status);
    return StopAllWaves{};
  }

  WaveAMDGPU &wave = GetOrCreateWave(wave_id);
  wave.SetExecMask(exec_mask);
  wave.UpdateStopReason(stop_reason);
  if (wave.IsStoppedByWatchpoint())
    if (std::optional<lldb::addr_t> watched_addr =
            GetTriggeredWatchpointAddress(wave_id))
      wave.SetStoppedByWatchpoint(*watched_addr);
  // A real breakpoint, step, or exception takes priority over a wave stopped
  // only to complete an all-stop operation. For an interrupt, remember the
  // first requested stop as the representative stop-reason wave.
  if (stop_reason != AMD_DBGAPI_WAVE_STOP_REASON_NONE ||
      !m_pending_notification_wave_id)
    m_pending_notification_wave_id = wave_id;
  return StopAllWaves{};
}

ProcessAMDGPU::EventAction
ProcessAMDGPU::handleDebugEvent(amd_dbgapi_event_id_t eventId,
                                amd_dbgapi_event_kind_t eventKind) {
  LLDB_LOGF(GetLog(GDBRLog::Plugin), "handleDebugEvent(%" PRIu64 ", %s)",
            eventId.handle, AmdDbgApiEventKindToString(eventKind));

  // Handle event kinds
  switch (eventKind) {
  case AMD_DBGAPI_EVENT_KIND_NONE:
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "No event received");
    break;

  case AMD_DBGAPI_EVENT_KIND_BREAKPOINT_RESUME:
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "Breakpoint resume event received");
    break;

  case AMD_DBGAPI_EVENT_KIND_WAVE_STOP:
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "Wave stop event received");
    return handleWaveStop(eventId);

  case AMD_DBGAPI_EVENT_KIND_WAVE_COMMAND_TERMINATED: {
    amd_dbgapi_wave_id_t wave_id;
    amd_dbgapi_status_t status = amd_dbgapi_event_get_info(
        eventId, AMD_DBGAPI_EVENT_INFO_WAVE, sizeof(wave_id), &wave_id);
    if (status != AMD_DBGAPI_STATUS_SUCCESS) {
      LLDB_LOGF(GetLog(GDBRLog::Plugin), "amd_dbgapi_event_get_info failed: %d",
                status);
      break;
    }
    // Stepping off the end of a wave produces no WAVE_STOP. Complete the
    // step even when the wave exited before a deferred step could start.
    auto pending = m_waves_pending_stop.extract(wave_id);
    if (m_stepping_waves.erase(wave_id) ||
        (pending && pending.mapped() == AfterStop::Step)) {
      m_stepping_wave_exited = true;
      return StopAllWaves{};
    }
    break;
  }

  case AMD_DBGAPI_EVENT_KIND_RUNTIME: {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "Runtime event received.");
    // Get runtime state for the event
    amd_dbgapi_runtime_state_t runtimeState = AMD_DBGAPI_RUNTIME_STATE_UNLOADED;
    amd_dbgapi_status_t status =
        amd_dbgapi_event_get_info(eventId, AMD_DBGAPI_EVENT_INFO_RUNTIME_STATE,
                                  sizeof(runtimeState), &runtimeState);

    if (status == AMD_DBGAPI_STATUS_SUCCESS) {
      // Handle different runtime states
      switch (runtimeState) {
      case AMD_DBGAPI_RUNTIME_STATE_LOADED_SUCCESS:
        LLDB_LOGF(GetLog(GDBRLog::Plugin), "Runtime loaded successfully");
        m_debugger->GpuRuntimeDidLoad();
        break;
      case AMD_DBGAPI_RUNTIME_STATE_LOADED_ERROR_RESTRICTION: {
        uint32_t major, minor, patch;
        amd_dbgapi_get_version(&major, &minor, &patch);
        std::string err_msg = llvm::formatv(
            "error: AMD GPU runtime version is not supported by the installed "
            "ROCm debug API (librocm-dbgapi v{0}.{1}.{2}). GPU debugging "
            "cannot proceed. Please upgrade ROCm.\n",
            major, minor, patch);
        LLDB_LOGF(GetLog(GDBRLog::Plugin), "%s", err_msg.c_str());
        // Send the error to the LLDB client via the CPU GDB server connection
        // so the user sees it in their console.
        m_debugger->SendErrorToClient(err_msg);
        // Mark the plugin as errored so it won't try to set up a GPU
        // connection or do further GPU debugging operations.
        m_debugger->SetErrorState();
        break;
      }
      case AMD_DBGAPI_RUNTIME_STATE_UNLOADED:
        LLDB_LOGF(GetLog(GDBRLog::Plugin), "Runtime unloaded");
        break;
      }
    }
    break;
  }

  case AMD_DBGAPI_EVENT_KIND_CODE_OBJECT_LIST_UPDATED: {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "Code object event received");
    UpdateCodeObjectList();
    break;
  }

  default:
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "Unknown event kind: %d", eventKind);
    break;
  }
  return {};
}

bool ProcessAMDGPU::UpdateCodeObjectList() {
  amd_dbgapi_code_object_id_t *code_object_list;
  size_t count;

  amd_dbgapi_process_id_t gpu_pid{GetID()};
  amd_dbgapi_status_t status = amd_dbgapi_process_code_object_list(
      gpu_pid, &count, &code_object_list, nullptr);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "Failed to get code object list: %d",
              status);
    return false;
  }

  DbgApiClientMemoryPtr<amd_dbgapi_code_object_id_t> code_objects_list_deleter(
      code_object_list);
  m_gpu_module_manager.BeginCodeObjectListUpdate();
  for (size_t i = 0; i < count; ++i) {
    uint64_t l_addr;
    char *uri_bytes;

    status = amd_dbgapi_code_object_get_info(
        code_object_list[i], AMD_DBGAPI_CODE_OBJECT_INFO_LOAD_ADDRESS,
        sizeof(l_addr), &l_addr);
    if (status != AMD_DBGAPI_STATUS_SUCCESS)
      continue;

    status = amd_dbgapi_code_object_get_info(
        code_object_list[i], AMD_DBGAPI_CODE_OBJECT_INFO_URI_NAME,
        sizeof(uri_bytes), &uri_bytes);
    if (status != AMD_DBGAPI_STATUS_SUCCESS)
      continue;

    DbgApiClientMemoryPtr<char> uri_bytes_deleter(uri_bytes);
    LLDB_LOGF(GetLog(GDBRLog::Plugin),
              "Code object %zu: %s at address %" PRIu64, i, uri_bytes, l_addr);

    m_gpu_module_manager.CodeObjectIsLoaded(uri_bytes, l_addr);
  }
  m_gpu_module_manager.EndCodeObjectListUpdate();
  return true;
}

void ProcessAMDGPU::DidStopWavesAfterAttach() {
  // As after an interrupt, the selected lane reports SIGSTOP.
  m_interrupt_pending = true;
  UpdateThreads();
}

void ProcessAMDGPU::UpdateThreadListFromWaves() {
  UpdateWaveList();

  // Remove dead threads.
  m_threads.erase(
      std::remove_if(m_threads.begin(), m_threads.end(),
                     [this](const auto &t) {
                       ThreadAMDGPU &thread = static_cast<ThreadAMDGPU &>(*t);
                       if (thread.IsShadowThread())
                         return true;

                       return m_waves.count(thread.GetDbgApiWaveID()) == 0;
                     }),
      m_threads.end());

}

template <typename T>
static llvm::Error QueryWaveInfo(amd_dbgapi_wave_id_t wave_id,
                                 amd_dbgapi_wave_info_t info_type, T *dest) {
  amd_dbgapi_status_t status =
      amd_dbgapi_wave_get_info(wave_id, info_type, sizeof(*dest), dest);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "Failed to get %s for wave %" PRIu64 ": status=%s",
        AmdDbgApiWaveInfoKindToString(info_type), wave_id.handle,
        AmdDbgApiStatusToString(status));
  }
  return llvm::Error::success();
}

llvm::Expected<DbgApiWaveInfo>
ProcessAMDGPU::GetWaveInfo(amd_dbgapi_wave_id_t wave_id) {
  DbgApiWaveInfo wave_info;

  if (llvm::Error err =
          QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_STATE, &wave_info.state))
    return err;

  if (llvm::Error err = QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_WORKGROUP,
                                      &wave_info.workgroup_id))
    return err;

  if (llvm::Error err = QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_DISPATCH,
                                      &wave_info.dispatch_id))
    return err;

  if (llvm::Error err = QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_QUEUE,
                                      &wave_info.queue_id))
    return err;

  if (llvm::Error err = QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_AGENT,
                                      &wave_info.agent_id))
    return err;

  if (llvm::Error err =
          QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_ARCHITECTURE,
                        &wave_info.architecture_id))
    return err;

  if (llvm::Error err =
          QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_WORKGROUP_COORD,
                        &wave_info.workgroup_coord))
    return err;

  if (llvm::Error err =
          QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_WAVE_NUMBER_IN_WORKGROUP,
                        &wave_info.index_in_workgroup))
    return err;

  if (llvm::Error err = QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_LANE_COUNT,
                                      &wave_info.num_lanes_supported))
    return err;

  // Some information can only be queried if the wave is stopped.
  if (wave_info.state == AMD_DBGAPI_WAVE_STATE_STOP) {
    if (llvm::Error err = QueryWaveInfo(
            wave_id, AMD_DBGAPI_WAVE_INFO_STOP_REASON, &wave_info.stop_reason))
      return err;

    if (llvm::Error err =
            QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_PC, &wave_info.pc))
      return err;

    if (llvm::Error err = QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_EXEC_MASK,
                                        &wave_info.exec_mask))
      return err;
  }

  return wave_info;
}

std::optional<lldb::addr_t>
ProcessAMDGPU::GetTriggeredWatchpointAddress(amd_dbgapi_wave_id_t wave_id) {
  amd_dbgapi_watchpoint_list_t triggered = {};
  if (llvm::Error err = QueryWaveInfo(wave_id, AMD_DBGAPI_WAVE_INFO_WATCHPOINTS,
                                      &triggered)) {
    LLDB_LOG_ERROR(GetLog(GDBRLog::Plugin), std::move(err), "{0}");
    return std::nullopt;
  }
  DbgApiClientMemoryPtr<amd_dbgapi_watchpoint_id_t> watchpoint_ids(
      triggered.watchpoint_ids);

  for (size_t i = 0; i < triggered.count; ++i) {
    auto it = llvm::find_if(m_dbgapi_watchpoints, [&](const auto &entry) {
      return entry.second.id.handle == watchpoint_ids.get()[i].handle;
    });
    if (it != m_dbgapi_watchpoints.end())
      return it->first;
  }
  return std::nullopt;
}

llvm::Expected<DbgApiClientMemoryPtr<amd_dbgapi_wave_id_t>>
ProcessAMDGPU::GetWaveList(size_t *count, amd_dbgapi_changed_t *changed) {
  const bool restore_wave_creation = !m_wave_creation_stopped;
  auto ResetWaveCreation = llvm::make_scope_exit([this, restore_wave_creation] {
    if (restore_wave_creation)
      if (auto error = SetWaveCreationStopped(false))
        LLDB_LOG_ERROR(GetLog(GDBRLog::Plugin), std::move(error),
                       "Error: Failed to enable wave creation: {0}");
  });

  // Stop creating new waves get an accurate count.
  if (llvm::Error error = SetWaveCreationStopped(true))
    return error;

  // Get the list of waves
  amd_dbgapi_wave_id_t *wave_list = nullptr;
  if (auto error = RunAmdDbgApiCommand([&] {
        return amd_dbgapi_process_wave_list(GetDbgApiProcessID(), count,
                                            &wave_list, changed);
      }))
    return error;

  return DbgApiClientMemoryPtr<amd_dbgapi_wave_id_t>(wave_list);
}

llvm::Error ProcessAMDGPU::SetWaveCreationStopped(bool stopped) {
  if (m_wave_creation_stopped == stopped)
    return llvm::Error::success();

  amd_dbgapi_wave_creation_t mode =
      stopped ? AMD_DBGAPI_WAVE_CREATION_STOP : AMD_DBGAPI_WAVE_CREATION_NORMAL;
  if (llvm::Error error = RunAmdDbgApiCommand([this, mode] {
        return amd_dbgapi_process_set_wave_creation(GetDbgApiProcessID(), mode);
      }))
    return error;

  m_wave_creation_stopped = stopped;
  return llvm::Error::success();
}

llvm::Expected<bool> ProcessAMDGPU::AdvanceStopAllWaves() {
  if (!m_stopping_all_waves) {
    // Freeze wave creation before taking the first snapshot so the operation
    // can converge on a stable set of waves.
    if (llvm::Error error = SetWaveCreationStopped(true))
      return std::move(error);
    m_stopping_all_waves = true;
  }

  size_t count = 0;
  llvm::Expected<DbgApiClientMemoryPtr<amd_dbgapi_wave_id_t>> maybe_wave_list =
      GetWaveList(&count, nullptr);
  if (!maybe_wave_list)
    return maybe_wave_list.takeError();

  for (size_t i = 0; i < count; ++i) {
    amd_dbgapi_wave_id_t wave_id = maybe_wave_list->get()[i];

    amd_dbgapi_wave_state_t state;
    amd_dbgapi_status_t status = amd_dbgapi_wave_get_info(
        wave_id, AMD_DBGAPI_WAVE_INFO_STATE, sizeof(state), &state);
    if (status == AMD_DBGAPI_STATUS_ERROR_INVALID_WAVE_ID) {
      // The wave terminated after the snapshot was taken. A pending request,
      // if any, remains tracked until WAVE_COMMAND_TERMINATED arrives.
      continue;
    }
    if (status != AMD_DBGAPI_STATUS_SUCCESS)
      return llvm::createStringError(
          llvm::inconvertibleErrorCode(),
          "Failed to get state for wave %" PRIu64 ": status=%s", wave_id.handle,
          AmdDbgApiStatusToString(status));

    if (state == AMD_DBGAPI_WAVE_STATE_STOP) {
      // This wave needs no stop request.
      continue;
    }

    if (m_waves_pending_stop.count(wave_id)) {
      // A previous stop request is still in flight and the wave continues to
      // report RUN. Do not send a duplicate request; wait for its event.
      continue;
    }

    status = amd_dbgapi_wave_stop(wave_id);
    if (status == AMD_DBGAPI_STATUS_SUCCESS) {
      // Track the request until WAVE_STOP or WAVE_COMMAND_TERMINATED arrives.
      m_waves_pending_stop.emplace(wave_id, AfterStop::StayStopped);
      continue;
    }
    if (status == AMD_DBGAPI_STATUS_ERROR_INVALID_WAVE_ID) {
      // The wave terminated between the state query and stop request.
      continue;
    }
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "Failed to stop wave %" PRIu64 ": status=%s",
                                   wave_id.handle,
                                   AmdDbgApiStatusToString(status));
  }

  if (!m_waves_pending_stop.empty()) {
    // A later notifier callback will advance the operation again.
    return false;
  }

  // Every live wave is stopped and every stop request is acknowledged.
  m_stopping_all_waves = false;
  return true;
}

WaveAMDGPU &ProcessAMDGPU::GetOrCreateWave(amd_dbgapi_wave_id_t wave_id) {
  auto [it, inserted] =
      m_waves.try_emplace(wave_id, std::make_shared<WaveAMDGPU>(wave_id));
  if (inserted)
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "New wave: %" PRIu64, wave_id.handle);
  return *it->second;
}

void ProcessAMDGPU::UpdateWaveList() {
  Log *log = GetLog(GDBRLog::Plugin);

  // Get the list of waves
  size_t count = 0;
  amd_dbgapi_changed_t changed = AMD_DBGAPI_CHANGED_NO;
  auto maybe_wave_list = GetWaveList(&count, &changed);
  if (!maybe_wave_list) {
    LLDB_LOG_ERROR(log, maybe_wave_list.takeError(),
                   "Failed to get wave list: {0}");
    m_waves.clear();
    return;
  }
  amd_dbgapi_wave_id_t *wave_list = maybe_wave_list->get();

  if (changed == AMD_DBGAPI_CHANGED_NO) {
    LLDB_LOGF(log, "No changes in wave list");
    return;
  }

  WaveIdSet waves_with_threads;
  for (const auto &thread : m_threads) {
    ThreadAMDGPU &gpu_thread = static_cast<ThreadAMDGPU &>(*thread);
    if (!gpu_thread.IsShadowThread())
      waves_with_threads.insert(gpu_thread.GetDbgApiWaveID());
  }

  // Reconcile wave lifetime and cached metadata. Stop reasons are updated only
  // while processing the corresponding WAVE_STOP event.
  WaveIdSet live_waves;
  for (size_t i = 0; i < count; ++i) {
    amd_dbgapi_wave_id_t wave_id = wave_list[i];
    live_waves.insert(wave_id);
    WaveAMDGPU &wave = GetOrCreateWave(wave_id);

    if (llvm::Expected<DbgApiWaveInfo> wave_info = GetWaveInfo(wave_id)) {
      wave.SetDbgApiInfo(*wave_info);
      if (!waves_with_threads.count(wave_id)) {
        wave.AddThreadsToList(*this, m_threads);
        waves_with_threads.insert(wave_id);
      }
    } else {
      LLDB_LOG_ERROR(log, wave_info.takeError(),
                     "Failed to get wave info for wave {1}. {0}",
                     wave_id.handle);
    }
  }

  // Remove any waves from m_waves that are not in the live_waves set.
  // Removing from a std::unordered_map invalidates only the current iterator,
  // so we explicitly control the iterator opdate in this loop.
  for (auto it = m_waves.begin(); it != m_waves.end();) {
    if (live_waves.count(it->first)) {
      ++it;
    } else {
      LLDB_LOGF(log, "Removing dead wave: %" PRIu64, it->first.handle);
      it = m_waves.erase(it);
    }
  }
}
