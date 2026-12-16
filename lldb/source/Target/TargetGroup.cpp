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
#include <utility>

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

static constexpr const char *g_resume_refused =
    "cannot resume while the target group is stopping or resuming its targets";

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

/// Whether \p process is stopped for the user, so that a group resume can
/// resume it. A public eStateStopped is not enough: breakpoint commands and
/// stop hooks run after the stop is public, and can restart the process.
static bool CountsAsStopped(Process &process) {
  return !IsRunLockTaken(process) && process.IsStoppedForUser();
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

/// Whether the calling thread is the private state thread of one of
/// \p members. A plug-in can resume a GPU from the CPU's private state thread,
/// so checking only the GPU's thread is not enough.
static bool IsOnPrivateStateThread(llvm::ArrayRef<ProcessSP> members) {
  return llvm::any_of(members, [](const ProcessSP &process_sp) {
    return process_sp->CurrentThreadIsPrivateStateThread();
  });
}

/// Whether \p stop_info is what the group's interrupt looks like on
/// \p thread, rather than a stop of the thread's own.
static bool LooksInterrupted(Thread &thread, StopInfo &stop_info,
                             int32_t sigstop, int32_t sigint) {
  switch (stop_info.GetStopReason()) {
  case eStopReasonInterrupt:
    // A server can report the interrupt itself.
    return true;
  case eStopReasonSignal:
    return stop_info.GetValue() == sigstop || stop_info.GetValue() == sigint;
  case eStopReasonTrace:
    // An interrupt during a step that LLDB runs for itself, such as the step
    // over a breakpoint when a process resumes from it. Thread::GetStopInfo()
    // reports a finished step that the user asked for as
    // eStopReasonPlanComplete instead.
    return true;
  case eStopReasonBreakpoint:
    // ShouldSelect() is false when all breakpoints at this site are internal
    // to LLDB, such as a temporary breakpoint used for stepping. A step that
    // finished at one keeps its stop.
    return !thread.GetCompletedPlan() && !stop_info.ShouldSelect();
  default:
    return false;
  }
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
  const UnixSignalsSP &signals_sp = process.GetUnixSignals();
  const int32_t sigstop = signals_sp->GetSignalNumberFromName("SIGSTOP");
  const int32_t sigint = signals_sp->GetSignalNumberFromName("SIGINT");
  ThreadList &threads = process.GetThreadList();
  std::lock_guard<std::recursive_mutex> guard(threads.GetMutex());
  // Look at every thread before changing any stop reason. If one thread
  // stopped for a reason of its own, such as a user breakpoint, an exception
  // or a finished step, all threads keep their reasons.
  std::vector<ThreadSP> interrupted_threads;
  ThreadSP first_thread_that_ran_sp;
  for (const ThreadSP &thread_sp : threads.Threads()) {
    // A thread that was suspended during the last resume did not run, so
    // the interrupt did not stop it. It still carries the reason of an
    // earlier stop.
    if (thread_sp->GetTemporaryResumeState() == eStateSuspended)
      continue;
    if (!first_thread_that_ran_sp)
      first_thread_that_ran_sp = thread_sp;
    StopInfoSP stop_info_sp = thread_sp->GetStopInfo();
    if (!stop_info_sp || stop_info_sp->GetStopReason() == eStopReasonNone ||
        stop_info_sp->GetStopReason() == eStopReasonTargetSync)
      continue;
    if (!LooksInterrupted(*thread_sp, *stop_info_sp, sigstop, sigint))
      return;
    interrupted_threads.push_back(thread_sp);
  }
  // Some servers report an interrupt without identifying a thread. Show the
  // reason on the first thread that ran.
  if (interrupted_threads.empty() && first_thread_that_ran_sp)
    interrupted_threads.push_back(first_thread_that_ran_sp);
  for (const ThreadSP &thread_sp : interrupted_threads)
    thread_sp->SetStopInfo(
        StopInfo::CreateStopReasonTargetSync(*thread_sp, sync_target_sp));
}

/// Warn about the peers that did not finish stopping within their
/// target.process.interrupt-timeout. The group leaves them running.
static void ReportStopTimeouts(Process &initiator,
                               llvm::ArrayRef<ProcessSP> timed_out) {
  for (const ProcessSP &process_sp : timed_out) {
    // A peer can have stopped while another thread still runs that stop's
    // breakpoint commands or stop hooks, which can resume it. Its stop is
    // then public and its run lock free, but it is not stopped for the user
    // yet.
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
}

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

//===----------------------------------------------------------------------===//
// Group stops
//===----------------------------------------------------------------------===//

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

void TargetGroupWithRunControl::ProcessDidRestart(Process &process) {
  std::shared_ptr<TargetGroupWithRunControl> group_sp =
      GetEnabledGroup(process);
  if (!group_sp)
    return;
  bool pending = false;
  {
    std::lock_guard<std::mutex> guard(group_sp->m_run_mutex);
    pending =
        group_sp->FindPendingStop(process) != group_sp->m_pending_stops.end();
  }
  // The interrupt that the group sent while LLDB decided this stop found the
  // process stopped, so the process dropped it.
  if (pending)
    process.SendAsyncInterrupt();
}

void TargetGroupWithRunControl::StopPeers(Process &initiator) {
  const std::vector<ProcessSP> members = GetResumeOrder();
  if (IsOnPrivateStateThread(members))
    return;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    // Stop the group once the resume has started every process. See
    // HandleStopsDuringResume().
    if (IsResuming()) {
      m_stops_during_resume.push_back(initiator.shared_from_this());
      return;
    }
  }
  // A group resume cannot start before InterruptPeers() records the peers:
  // it refuses to start while the initiator publishes its stop, which is the
  // case whenever ProcessDidStop() runs.
  InterruptPeers(initiator, members);
}

void TargetGroupWithRunControl::InterruptPeers(
    Process &stopped_process, llvm::ArrayRef<ProcessSP> candidates) {
  // If the process resumed meanwhile, for example while its stop waited for
  // a group resume to end, its stop is over and the peers keep running.
  if (stopped_process.GetState() != eStateStopped ||
      IsRunLockTaken(stopped_process))
    return;

  const TargetSP sync_target_sp =
      stopped_process.GetTarget().shared_from_this();
  const auto now = std::chrono::steady_clock::now();
  std::vector<ProcessSP> peers;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    for (const ProcessSP &peer_sp : candidates) {
      if (peer_sp.get() == &stopped_process || !NeedsToStop(*peer_sp) ||
          FindPendingStop(*peer_sp) != m_pending_stops.end())
        continue;
      m_pending_stops.push_back(
          {peer_sp, sync_target_sp, now + peer_sp->GetInterruptTimeout()});
      peers.push_back(peer_sp);
    }
  }
  if (peers.empty())
    return;
  LLDB_LOG(GetLog(LLDBLog::Process), "{0} stops its target group",
           GetTargetName(*sync_target_sp));
  for (const ProcessSP &peer_sp : peers)
    InterruptUnlessInExpression(*peer_sp);
  // Select the target that triggered the group stop. If no peer needed an
  // interrupt, leave the user's target selection alone.
  sync_target_sp->GetDebugger().GetTargetList().SetSelectedTarget(
      sync_target_sp);
}

//===----------------------------------------------------------------------===//
// Pending stops
//===----------------------------------------------------------------------===//

std::vector<TargetGroupWithRunControl::PendingStop>::iterator
TargetGroupWithRunControl::FindPendingStop(Process &process) {
  return llvm::find_if(m_pending_stops, [&](const PendingStop &pending) {
    return pending.process_wp.lock().get() == &process;
  });
}

bool TargetGroupWithRunControl::TakePendingStop(Process &process,
                                                bool interrupted) {
  TargetSP sync_target_sp;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    auto it = FindPendingStop(process);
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

void TargetGroupWithRunControl::PrunePendingStops(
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

//===----------------------------------------------------------------------===//
// Group resumes
//===----------------------------------------------------------------------===//

std::optional<Status> TargetGroupWithRunControl::Resume(Process &process) {
  if (std::shared_ptr<TargetGroupWithRunControl> group_sp =
          GetEnabledGroup(process))
    return group_sp->ResumeGroup(process);
  return std::nullopt;
}

std::optional<Status>
TargetGroupWithRunControl::ResumeGroup(Process &initiator) {
  const std::vector<ProcessSP> members = GetResumeOrder();
  // On a private state thread, a plug-in resumes one process on purpose.
  // Let Process::Resume() also handle a single process, and report errors
  // such as an attempt to resume a process that is already running.
  if (IsOnPrivateStateThread(members) || members.size() < 2 ||
      initiator.GetState() != eStateStopped || IsRunLockTaken(initiator))
    return std::nullopt;

  std::vector<ProcessSP> timed_out;
  std::vector<ProcessSP> still_stopping;
  std::vector<ProcessSP> to_resume;
  bool waiting = false;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    if (IsResuming()) {
      if (ConsumeResumePermission(initiator))
        return std::nullopt;
      return Status::FromErrorString(g_resume_refused);
    }
    PrunePendingStops(timed_out, still_stopping);
    // Also refuse while a member publishes a stop. A peer that publishes its
    // stop is not stopped for the user yet, so this resume would skip it. Any
    // other member is about to interrupt its peers. See
    // Process::PublishUserStop().
    waiting = !m_pending_stops.empty() ||
              llvm::any_of(members, [](const ProcessSP &process_sp) {
                return process_sp->IsPublishingStop();
              });
    if (!waiting) {
      m_resume_thread = std::this_thread::get_id();
      // Resume only the processes that are stopped as this resume starts. A
      // process that stops after that has a stop that the user has not seen
      // yet, and stops the group when this resume ends.
      for (const ProcessSP &process_sp : members)
        if (process_sp.get() == &initiator || CountsAsStopped(*process_sp))
          to_resume.push_back(process_sp);
    }
  }
  ReportStopTimeouts(initiator, timed_out);
  if (waiting) {
    // A peer can miss an interrupt sent before it starts running. Interrupt
    // it again.
    for (const ProcessSP &process_sp : still_stopping)
      InterruptUnlessInExpression(*process_sp);
    return Status::FromErrorString(g_resume_refused);
  }

  LLDB_LOG(GetLog(LLDBLog::Process), "{0} resumes its target group",
           GetTargetName(initiator.GetTarget()));
  std::vector<ProcessSP> resumed_peers;
  Status error = ResumeMembers(initiator, to_resume, resumed_peers);
  // If the initiator failed to resume, stop the peers that this resume
  // started.
  FinishGroupResume(initiator,
                    error.Fail() ? resumed_peers : std::vector<ProcessSP>());
  return error;
}

bool TargetGroupWithRunControl::ConsumeResumePermission(Process &process) {
  if (m_resume_thread != std::this_thread::get_id() ||
      m_resuming_process_wp.lock().get() != &process)
    return false;
  m_resuming_process_wp.reset();
  return true;
}

Status TargetGroupWithRunControl::ResumeMembers(
    Process &initiator, llvm::ArrayRef<ProcessSP> to_resume,
    std::vector<ProcessSP> &resumed_peers) {
  for (const ProcessSP &process_sp : to_resume) {
    const bool is_initiator = process_sp.get() == &initiator;
    // Skip a peer that started running since, and leave expression
    // evaluation undisturbed.
    if (!is_initiator && (!CountsAsStopped(*process_sp) ||
                          process_sp->GetModIDRef().IsRunningExpression()))
      continue;
    // Resume through Process::Resume(), so that the process takes its run
    // lock. It calls back into the group, and ConsumeResumePermission() lets
    // that call through.
    {
      std::lock_guard<std::mutex> guard(m_run_mutex);
      m_resuming_process_wp = process_sp;
    }
    Status error = process_sp->Resume();
    {
      // A Process::Resume() that bypassed the group, for example because the
      // group setting changed, left the permission.
      std::lock_guard<std::mutex> guard(m_run_mutex);
      m_resuming_process_wp.reset();
    }
    if (is_initiator) {
      if (error.Fail())
        return error;
    } else if (error.Success()) {
      resumed_peers.push_back(process_sp);
    } else {
      ReportWarning(initiator,
                    llvm::formatv("failed to resume {0} with its target "
                                  "group: {1}",
                                  GetTargetName(process_sp->GetTarget()),
                                  error.AsCString())
                        .str());
    }
  }
  return Status();
}

void TargetGroupWithRunControl::FinishGroupResume(
    Process &initiator, llvm::ArrayRef<ProcessSP> peers_to_stop) {
  // The user's stops go first, so that the peers show them as the reason of
  // the target sync.
  HandleStopsDuringResume();
  InterruptPeers(initiator, peers_to_stop);
  // More stops can arrive while we send interrupts. Keep the resume in
  // progress until every stop has interrupted its peers, so that another
  // resume cannot start first.
  std::unique_lock<std::mutex> lock(m_run_mutex);
  while (!m_stops_during_resume.empty()) {
    lock.unlock();
    HandleStopsDuringResume();
    lock.lock();
  }
  m_resume_thread = std::thread::id();
}

void TargetGroupWithRunControl::HandleStopsDuringResume() {
  std::vector<ProcessWP> stops;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    stops = std::exchange(m_stops_during_resume, {});
  }
  const std::vector<ProcessSP> members = GetResumeOrder();
  for (const ProcessWP &process_wp : stops) {
    ProcessSP process_sp = process_wp.lock();
    if (process_sp && llvm::is_contained(members, process_sp))
      InterruptPeers(*process_sp, members);
  }
}
