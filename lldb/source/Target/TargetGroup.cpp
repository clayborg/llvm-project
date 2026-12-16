//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/TargetGroup.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/ProcessRunLock.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/StopInfo.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/TargetGroupList.h"
#include "lldb/Target/TargetList.h"
#include "lldb/Target/Thread.h"
#include "lldb/Target/ThreadList.h"
#include "lldb/Target/UnixSignals.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <cassert>
#include <chrono>

using namespace lldb;
using namespace lldb_private;

char TargetGroup::ID;
char TargetGroupWithRunControl::ID;
char TargetGroupCPUAndAccelerators::ID;

TargetGroup::TargetGroup(TargetGroupList &group_list,
                         llvm::StringRef description)
    : m_debugger_wp(group_list.m_debugger.shared_from_this()),
      m_description(description), m_mutex(group_list.m_mutex) {}

TargetGroup::~TargetGroup() {
  assert(m_entries.empty() &&
         "target group destroyed while it still contains targets");
}

llvm::Error TargetGroup::ValidateTargetAddition(const TargetSP &, Role) const {
  return llvm::Error::success();
}

TargetGroupCPUAndAccelerators::TargetGroupCPUAndAccelerators(
    TargetGroupList &group_list, llvm::StringRef description)
    : Base(group_list, description) {}

llvm::Error
TargetGroupCPUAndAccelerators::ValidateTargetAddition(const TargetSP &,
                                                      Role role) const {
  switch (role) {
  case Role::CPU:
    if (!GetTargets().empty())
      return llvm::createStringError(
          "the CPU target must be the first target in the group");
    break;
  case Role::Accelerator:
    if (GetTargets(Role::CPU).size() != 1)
      return llvm::createStringError(
          "the group must contain one CPU target before adding accelerators");
    break;
  }
  return llvm::Error::success();
}

TargetSP TargetGroupCPUAndAccelerators::GetCPUTarget() const {
  std::vector<TargetSP> cpu_targets = GetTargets(Role::CPU);
  assert(cpu_targets.size() <= 1 &&
         "CPU and accelerator group contains multiple CPU targets");
  return cpu_targets.empty() ? nullptr : cpu_targets.front();
}

bool TargetGroupCPUAndAccelerators::IsRunControlEnabled() const {
  // Each target has its own settings. Use the CPU's setting even when a
  // GPU stops first so the whole group follows the same policy. The user
  // decides whether the targets stop and resume together, not the plug-in:
  // a plug-in works either way, and synchronizes the stops it needs itself
  // (see TargetGroupWithRunControl).
  TargetSP cpu_target_sp = GetCPUTarget();
  return cpu_target_sp && cpu_target_sp->GetGroupSynchronizePeers();
}

std::vector<ProcessSP> TargetGroupCPUAndAccelerators::GetResumeOrder() const {
  // The accelerators, then the CPU. At a breakpoint that a plug-in set in the
  // CPU, the plug-in can make the CPU's private state thread wait for an
  // accelerator to resume. Resuming the accelerators first means the CPU
  // never runs while they are stopped.
  std::vector<ProcessSP> processes;
  for (Role role : {Role::Accelerator, Role::CPU}) {
    for (const TargetSP &target_sp : GetTargets(role)) {
      ProcessSP process_sp = target_sp->GetProcessSP();
      if (process_sp && process_sp->IsAlive())
        processes.push_back(std::move(process_sp));
    }
  }
  return processes;
}

llvm::Error TargetGroup::AddTarget(const TargetSP &target_sp, Role role) {
  if (!target_sp)
    return llvm::createStringError(
        "cannot add a null target to a target group");
  if (!target_sp->IsValid())
    return llvm::createStringError(
        "cannot add an invalid target to a target group");

  DebuggerSP debugger_sp = m_debugger_wp.lock();
  if (!debugger_sp)
    return llvm::createStringError("target group's debugger no longer exists");
  if (&target_sp->GetDebugger() != debugger_sp.get())
    return llvm::createStringError("target belongs to a different debugger");

  std::lock_guard<std::recursive_mutex> guard(*m_mutex);
  for (const Entry &entry : m_entries) {
    TargetSP member_sp = entry.target_wp.lock();
    assert(member_sp && "target did not remove itself from its target group");
    if (!member_sp)
      continue;
    if (member_sp != target_sp)
      continue;
    if (entry.role == role)
      return llvm::Error::success();
    return llvm::createStringError(
        "target is already in the group with a different role");
  }

  if (llvm::Error error = ValidateTargetAddition(target_sp, role))
    return error;

  m_entries.push_back({target_sp, role});
  target_sp->AddTargetGroup(shared_from_this());
  return llvm::Error::success();
}

bool TargetGroup::RemoveTarget(const TargetSP &target_sp) {
  if (!target_sp)
    return false;

  std::lock_guard<std::recursive_mutex> guard(*m_mutex);
  bool removed = false;
  auto it = std::remove_if(
      m_entries.begin(), m_entries.end(), [&](const Entry &entry) {
        TargetSP member_sp = entry.target_wp.lock();
        assert(member_sp && "target did not remove itself from its "
                            "target group");
        if (member_sp == target_sp) {
          removed = true;
          return true;
        }
        return false;
      });
  m_entries.erase(it, m_entries.end());
  if (removed)
    target_sp->RemoveTargetGroup(this);
  return removed;
}

std::optional<TargetGroup::Role>
TargetGroup::GetRole(const TargetSP &target_sp) const {
  if (!target_sp)
    return std::nullopt;

  std::lock_guard<std::recursive_mutex> guard(*m_mutex);
  for (const Entry &entry : m_entries) {
    TargetSP member_sp = entry.target_wp.lock();
    assert(member_sp && "target did not remove itself from its target group");
    if (member_sp == target_sp)
      return entry.role;
  }
  return std::nullopt;
}

std::vector<TargetSP> TargetGroup::GetTargets() const {
  std::vector<TargetSP> targets;
  std::lock_guard<std::recursive_mutex> guard(*m_mutex);
  for (const Entry &entry : m_entries) {
    TargetSP target_sp = entry.target_wp.lock();
    assert(target_sp && "target did not remove itself from its target group");
    if (target_sp)
      targets.push_back(std::move(target_sp));
  }
  return targets;
}

std::vector<TargetSP> TargetGroup::GetTargets(Role role) const {
  std::vector<TargetSP> targets;
  std::lock_guard<std::recursive_mutex> guard(*m_mutex);
  for (const Entry &entry : m_entries) {
    if (entry.role != role)
      continue;
    TargetSP target_sp = entry.target_wp.lock();
    assert(target_sp && "target did not remove itself from its target group");
    if (target_sp)
      targets.push_back(std::move(target_sp));
  }
  return targets;
}

//===----------------------------------------------------------------------===//
// TargetGroupWithRunControl
//===----------------------------------------------------------------------===//

/// Name \p target as "target list" numbers it.
static std::string GetTargetName(Target &target) {
  const uint32_t index = target.GetDebugger().GetTargetList().GetIndexOfTarget(
      target.shared_from_this());
  if (index == UINT32_MAX)
    return "a target";
  return llvm::formatv("target #{0}", index).str();
}

static void ReportWarning(Process &process, std::string message) {
  LLDB_LOG(GetLog(LLDBLog::Process), "{0}", message);
  Debugger::ReportWarning(std::move(message),
                          process.GetTarget().GetDebugger().GetID());
}

/// Process::Resume() takes the public run lock before LLDB receives the
/// running event. During that gap, GetState() can still report eStateStopped.
static bool IsRunLockTaken(Process &process) {
  ProcessRunLock::ProcessRunLocker locker;
  return !locker.TryLock(&process.GetRunLock());
}

/// Should the group treat this process as stopped?
static bool CountsAsStopped(Process &process) {
  if (IsRunLockTaken(process))
    return false;
  // A breakpoint command can restart the process without taking the
  // public run lock. Check how LLDB finished handling the stop. An expression
  // that the user evaluates at a stop leaves the stop as it is.
  return process.IsStoppedForUser();
}

/// Whether a group stop must still stop this process. It may report
/// eStateStopped while its resume, or the breakpoint commands or stop hooks
/// of its stop, are still in progress. A process that publishes a stop is
/// stopped.
static bool NeedsToStop(Process &process) {
  if (CountsAsStopped(process) || process.IsPublishingStop())
    return false;
  const StateType state = process.GetState();
  return state == eStateRunning || state == eStateStepping ||
         state == eStateStopped;
}

/// Interrupt \p process, unless it evaluates an expression, which an
/// interrupt would make fail. If the expression is a breakpoint condition
/// that is false, ProcessDidRestart() interrupts the process afterwards.
/// Otherwise the next refused resume does.
static void InterruptUnlessInExpression(Process &process) {
  if (!process.GetModIDRef().IsRunningExpression())
    process.SendAsyncInterrupt();
}

/// Mark threads interrupted by the group as stopped in sync with
/// \p sync_target_sp.
///
/// The group stops a peer with an ordinary interrupt, which the server
/// reports as the SIGSTOP it used, so the client labels the stop: only it
/// knows why it sent the interrupt, since an interrupt request carries no
/// reason. The caller checks that the interrupt caused the stop.
static void SetTargetSyncStopInfo(Process &process,
                                  const TargetSP &sync_target_sp) {
  UnixSignalsSP signals_sp = process.GetUnixSignals();
  const int32_t sigstop = signals_sp
                              ? signals_sp->GetSignalNumberFromName("SIGSTOP")
                              : LLDB_INVALID_SIGNAL_NUMBER;
  const int32_t sigint = signals_sp
                             ? signals_sp->GetSignalNumberFromName("SIGINT")
                             : LLDB_INVALID_SIGNAL_NUMBER;
  ThreadList &threads = process.GetThreadList();
  std::lock_guard<std::recursive_mutex> guard(threads.GetMutex());
  // Collect candidates before changing any stop reasons. If any thread
  // stopped for a reason of its own, such as a user breakpoint, an exception
  // or a finished step, keep the original reasons for all threads.
  std::vector<ThreadSP> interrupted_threads;
  for (const ThreadSP &thread_sp : threads.Threads()) {
    // A thread that was suspended during the last resume did not run, so
    // the interrupt did not stop it. It still carries the reason of an
    // earlier stop.
    if (thread_sp->GetTemporaryResumeState() == eStateSuspended)
      continue;
    StopInfoSP stop_info_sp = thread_sp->GetStopInfo();
    if (!stop_info_sp)
      continue;
    // An interrupt during a step that LLDB runs for itself can look like a
    // trace or an internal breakpoint. For example, a process that resumes
    // from a breakpoint first single-steps over it.
    bool interrupted = false;
    switch (stop_info_sp->GetStopReason()) {
    case eStopReasonNone:
    case eStopReasonTargetSync:
      continue;
    case eStopReasonInterrupt:
      // A server can report the interrupt itself.
      interrupted = true;
      break;
    case eStopReasonSignal: {
      const int32_t signo = stop_info_sp->GetValue();
      interrupted = signo == sigstop || signo == sigint;
      break;
    }
    case eStopReasonTrace:
      // Thread::GetStopInfo() reports a step that the user asked for, and
      // that finished, as eStopReasonPlanComplete instead.
      interrupted = true;
      break;
    case eStopReasonBreakpoint:
      // ShouldSelect() is false when all breakpoints at this site are
      // internal to LLDB, such as a temporary breakpoint used for stepping.
      // A step that finished at one keeps its stop.
      interrupted =
          !thread_sp->GetCompletedPlan() && !stop_info_sp->ShouldSelect();
      break;
    default:
      break;
    }
    if (!interrupted)
      return;
    interrupted_threads.push_back(thread_sp);
  }
  // Some servers report an interrupt without identifying a thread.
  // Attach the reason to the first thread that ran so the user can see it.
  if (interrupted_threads.empty()) {
    for (const ThreadSP &thread_sp : threads.Threads()) {
      if (thread_sp->GetTemporaryResumeState() != eStateSuspended) {
        interrupted_threads.push_back(thread_sp);
        break;
      }
    }
  }
  for (const ThreadSP &thread_sp : interrupted_threads)
    thread_sp->SetStopInfo(
        StopInfo::CreateStopReasonTargetSync(*thread_sp, sync_target_sp));
}

static constexpr const char *g_resume_refused =
    "cannot resume while the target group is stopping or resuming its targets";

TargetGroupWithRunControl::TargetGroupWithRunControl(
    TargetGroupList &group_list, llvm::StringRef description)
    : Base(group_list, description) {}

std::shared_ptr<TargetGroupWithRunControl>
TargetGroupWithRunControl::GetEnabledGroup(Process &process) {
  std::shared_ptr<TargetGroupWithRunControl> group_sp =
      process.GetTarget()
          .GetFirstTargetGroupOfType<TargetGroupWithRunControl>();
  if (group_sp && group_sp->IsRunControlEnabled())
    return group_sp;
  return nullptr;
}

bool TargetGroupWithRunControl::IsOnPrivateStateThread() const {
  // A plug-in can resume a GPU from the CPU's private state thread.
  // Checking only the GPU's thread would turn that into a group resume.
  return llvm::any_of(GetResumeOrder(), [](const ProcessSP &process_sp) {
    return process_sp->CurrentThreadIsPrivateStateThread();
  });
}

void TargetGroupWithRunControl::EndResume() {
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    m_resume_in_progress = false;
  }
  m_run_cv.notify_all();
}

void TargetGroupWithRunControl::ProcessDidStop(Process &process,
                                               bool interrupted) {
  std::shared_ptr<TargetGroupWithRunControl> group_sp =
      GetEnabledGroup(process);
  if (!group_sp)
    return;
  // The initial stop on launch, attach or connect belongs to this process.
  if (process.GetResumeID() == 0)
    return;
  // A peer that a group stop interrupted does not stop the group again.
  if (group_sp->TakePendingStop(process, interrupted))
    return;
  // Ignore a stop that an expression or a synchronous resume delivers
  // through its own listener.
  if (process.IsHijackedForEvent(Process::eBroadcastBitStateChanged))
    return;
  group_sp->StopPeers(process);
}

bool TargetGroupWithRunControl::TakePendingStop(Process &process,
                                                bool interrupted) {
  TargetSP sync_target_sp;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    auto it = llvm::find_if(m_pending_stops, [&](const PendingStop &pending) {
      return pending.process_wp.lock().get() == &process;
    });
    if (it == m_pending_stops.end())
      return false;
    sync_target_sp = it->sync_target_wp.lock();
    // Until Process publishes this stop, IsPublishingStop() keeps a group
    // resume from starting, which would skip the peer.
    m_pending_stops.erase(it);
  }
  // The peer may have stopped on its own before the interrupt arrived.
  // Only our interrupt can justify changing its stop reason.
  if (interrupted && sync_target_sp)
    SetTargetSyncStopInfo(process, sync_target_sp);
  return true;
}

void TargetGroupWithRunControl::ProcessDidRestart(Process &process) {
  std::shared_ptr<TargetGroupWithRunControl> group_sp =
      GetEnabledGroup(process);
  if (!group_sp)
    return;
  bool pending = false;
  {
    std::lock_guard<std::mutex> guard(group_sp->m_run_mutex);
    pending = llvm::any_of(group_sp->m_pending_stops,
                           [&](const PendingStop &pending) {
                             return pending.process_wp.lock().get() == &process;
                           });
  }
  // The interrupt that the group sent while LLDB decided this stop found the
  // process stopped, so the process dropped it.
  if (pending)
    process.SendAsyncInterrupt();
}

void TargetGroupWithRunControl::StopPeers(Process &initiator) {
  if (IsOnPrivateStateThread())
    return;

  {
    std::unique_lock<std::mutex> lock(m_run_mutex);
    // Waiting for the group resume on this thread would deadlock.
    if (m_resume_in_progress && m_resume_thread == std::this_thread::get_id())
      return;
    // Wait for a group resume on another thread to finish, so that the peers
    // it resumes are running when they get the interrupt: a process can miss
    // an interrupt sent before it starts running.
    if (!m_run_cv.wait_for(lock, initiator.GetInterruptTimeout(),
                           [this] { return !m_resume_in_progress; })) {
      lock.unlock();
      ReportWarning(initiator,
                    llvm::formatv("{0} stopped, but its target group is busy: "
                                  "not stopping the group's other targets",
                                  GetTargetName(initiator.GetTarget()))
                        .str());
      return;
    }
  }
  InterruptPeers(initiator);
}

void TargetGroupWithRunControl::InterruptPeers(Process &initiator) {
  // Stop the peers only if the initiator is still stopped. If it resumed
  // meanwhile, for example while StopPeers waited for a group resume, its
  // stop is over and the peers should keep running. Check the run lock too:
  // Process::Resume() takes it before GetState() changes.
  if (initiator.GetState() != eStateStopped || IsRunLockTaken(initiator))
    return;

  const TargetSP initiator_target_sp = initiator.GetTarget().shared_from_this();
  const auto now = std::chrono::steady_clock::now();
  std::vector<ProcessSP> peers;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    for (const ProcessSP &peer_sp : GetResumeOrder()) {
      if (peer_sp.get() == &initiator || !NeedsToStop(*peer_sp) ||
          llvm::any_of(m_pending_stops, [&](const PendingStop &pending) {
            return pending.process_wp.lock() == peer_sp;
          }))
        continue;
      m_pending_stops.push_back(
          {peer_sp, initiator_target_sp, now + peer_sp->GetInterruptTimeout()});
      peers.push_back(peer_sp);
    }
  }
  if (peers.empty())
    return;
  LLDB_LOG(GetLog(LLDBLog::Process), "{0} stops its target group",
           GetTargetName(*initiator_target_sp));
  // A refused resume interrupts a peer that ran an expression for another
  // reason.
  for (const ProcessSP &peer_sp : peers)
    InterruptUnlessInExpression(*peer_sp);
  // Select the target that triggered the group stop. If no peer needed an
  // interrupt, leave the user's target selection alone.
  initiator_target_sp->GetDebugger().GetTargetList().SetSelectedTarget(
      initiator_target_sp);
}

void TargetGroupWithRunControl::UpdatePendingStops(
    std::vector<ProcessSP> &timed_out, std::vector<ProcessSP> &still_stopping) {
  const auto now = std::chrono::steady_clock::now();
  llvm::erase_if(m_pending_stops, [&](const PendingStop &pending) {
    // Forget a peer that exited, or that is stopped for the user although its
    // stop never reached TakePendingStop().
    ProcessSP process_sp = pending.process_wp.lock();
    if (!process_sp || !process_sp->IsAlive() || CountsAsStopped(*process_sp))
      return true;
    // A peer that publishes its stop is about to answer the group stop in
    // TakePendingStop(). Keep waiting for it, without a timeout or another
    // interrupt.
    if (process_sp->IsPublishingStop())
      return false;
    if (now >= pending.deadline) {
      timed_out.push_back(process_sp);
      return true;
    }
    still_stopping.push_back(process_sp);
    return false;
  });
}

std::optional<Status> TargetGroupWithRunControl::Resume(Process &process) {
  if (std::shared_ptr<TargetGroupWithRunControl> group_sp =
          GetEnabledGroup(process))
    return group_sp->ResumeGroup(process);
  return std::nullopt;
}

std::optional<Status>
TargetGroupWithRunControl::ResumeGroup(Process &initiator) {
  // On a private state thread, resume only this process: a plug-in resumes
  // one process there on purpose.
  if (IsOnPrivateStateThread())
    return std::nullopt;
  // Let Process::Resume() handle a single process and report errors
  // such as an attempt to resume a process that is already running.
  const std::vector<ProcessSP> processes = GetResumeOrder();
  if (processes.size() < 2 || initiator.GetState() != eStateStopped ||
      IsRunLockTaken(initiator))
    return std::nullopt;
  std::vector<ProcessSP> timed_out;
  std::vector<ProcessSP> still_stopping;
  bool waiting = false;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    if (m_resume_in_progress) {
      // Allow the group's own call to Process::Resume() exactly once.
      // Clear the marker now so a callback on this thread cannot reuse it.
      if (m_resume_thread == std::this_thread::get_id() &&
          m_resuming_process_wp.lock().get() == &initiator) {
        m_resuming_process_wp.reset();
        return std::nullopt;
      }
      return Status::FromErrorString(g_resume_refused);
    }
    UpdatePendingStops(timed_out, still_stopping);
    // Also refuse while a member publishes a stop. A peer that publishes its
    // stop is not stopped for the user yet, so this resume would skip it. Any
    // other member is about to interrupt its peers. See
    // Process::PublishUserStop().
    waiting = !m_pending_stops.empty() ||
              llvm::any_of(processes, [](const ProcessSP &process_sp) {
                return process_sp->IsPublishingStop();
              });
    if (!waiting) {
      m_resume_in_progress = true;
      m_resume_thread = std::this_thread::get_id();
    }
  }
  // A peer that did not stop in time keeps running. A peer can also have
  // stopped while another thread still runs that stop's breakpoint commands
  // or stop hooks, which can resume it. Its stop is then public and its run
  // lock free, but it is not stopped for the user yet.
  for (const ProcessSP &process_sp : timed_out) {
    const bool stopped =
        process_sp->GetState() == eStateStopped && !IsRunLockTaken(*process_sp);
    ReportWarning(
        initiator,
        llvm::formatv(stopped ? "{0} stopped, but its breakpoint commands or "
                                "stop hooks were still running after {1} "
                                "seconds"
                              : "{0} did not stop with its target group "
                                "within {1} seconds",
                      GetTargetName(process_sp->GetTarget()),
                      process_sp->GetInterruptTimeout().count())
            .str());
  }
  if (waiting) {
    // A peer can miss an interrupt sent before it starts running. Interrupt
    // it again.
    for (const ProcessSP &process_sp : still_stopping)
      InterruptUnlessInExpression(*process_sp);
    return Status::FromErrorString(g_resume_refused);
  }

  Log *log = GetLog(LLDBLog::Process);
  LLDB_LOG(log, "{0} resumes its target group",
           GetTargetName(initiator.GetTarget()));

  // Use the normal public resume path so each process takes its run lock.
  auto resume = [this](Process &process) {
    {
      std::lock_guard<std::mutex> guard(m_run_mutex);
      m_resuming_process_wp = process.shared_from_this();
    }
    Status error = process.Resume();
    // The group setting can change between calls. If Resume() bypassed
    // the group, it never consumed the marker above.
    std::lock_guard<std::mutex> guard(m_run_mutex);
    m_resuming_process_wp.reset();
    return error;
  };
  // Resume only the peers that are stopped as this resume starts. A peer
  // that stops after that has a stop that the user has not seen yet. The
  // delivery of that stop waits for this resume to end, then stops the
  // group.
  std::vector<ProcessSP> to_resume;
  for (const ProcessSP &process_sp : processes)
    if (process_sp.get() == &initiator || CountsAsStopped(*process_sp))
      to_resume.push_back(process_sp);
  Status error;
  bool resumed_a_peer = false;
  for (const ProcessSP &process_sp : to_resume) {
    if (process_sp.get() == &initiator) {
      error = resume(initiator);
      if (error.Fail())
        break;
      continue;
    }
    // Skip peers that started running since, and leave expression
    // evaluation undisturbed.
    if (!CountsAsStopped(*process_sp) ||
        process_sp->GetModIDRef().IsRunningExpression())
      continue;
    Status peer_error = resume(*process_sp);
    if (peer_error.Success()) {
      resumed_a_peer = true;
      continue;
    }
    ReportWarning(initiator,
                  llvm::formatv("failed to resume {0} with its target group: "
                                "{1}",
                                GetTargetName(process_sp->GetTarget()),
                                peer_error.AsCString())
                      .str());
  }
  // If the initiating process failed to resume after a peer resumed, stop
  // the peers again before another resume can start. This can also
  // interrupt peers already running before the resume request.
  if (error.Fail() && resumed_a_peer)
    InterruptPeers(initiator);
  EndResume();
  return error;
}
