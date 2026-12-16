//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/TargetGroup.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/TargetGroupList.h"
#include "lldb/Target/TargetList.h"
#include "lldb/Target/ThreadList.h"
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

// A stop hook may still restart a stopped peer. Once publication begins,
// the peer is committed to staying stopped.
static bool NeedsToStop(Process &process) {
  if (process.IsStoppedForUser() || process.IsPublishingStop())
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

/// Warn about the peers that did not finish stopping within their
/// target.process.interrupt-timeout. The group leaves them running.
static void ReportStopTimeouts(Process &initiator,
                               llvm::ArrayRef<ProcessSP> timed_out) {
  for (const ProcessSP &process_sp : timed_out) {
    const bool stopped = process_sp->IsStoppedAndUnlocked();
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
  if (!group_sp)
    return nullptr;
  if (group_sp->IsRunControlEnabled())
    return group_sp;
  std::lock_guard<std::mutex> guard(group_sp->m_run_mutex);
  group_sp->m_pending_stops.clear();
  group_sp->m_stops_during_resume.clear();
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
  {
    std::lock_guard<std::mutex> guard(group_sp->m_run_mutex);
    if (group_sp->FindPendingStop(process) == group_sp->m_pending_stops.end())
      return;
  }
  // The process may have dropped our first interrupt while stopped.
  process.SendAsyncInterrupt();
}

void TargetGroupWithRunControl::StopPeers(Process &initiator) {
  const std::vector<ProcessSP> members = GetResumeOrder();
  if (IsOnPrivateStateThread(members))
    return;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    if (m_resuming) {
      m_stops_during_resume.push_back(initiator.shared_from_this());
      return;
    }
  }
  // The initiator is publishing its stop, so a resume cannot start here.
  InterruptPeers(initiator, members);
}

void TargetGroupWithRunControl::InterruptPeers(
    Process &stopped_process, llvm::ArrayRef<ProcessSP> candidates) {
  // If the process resumed meanwhile, for example while its stop waited for
  // a group resume to end, its stop is over and the peers keep running.
  if (!stopped_process.IsStoppedAndUnlocked())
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
    // IsPublishingStop() still blocks resumes while we label the stop.
    m_pending_stops.erase(it);
  }
  // A signal alone cannot tell us whether LLDB requested an interrupt.
  if (interrupted && sync_target_sp)
    process.GetThreadList().SetTargetSyncStopInfo(sync_target_sp);
  return true;
}

void TargetGroupWithRunControl::PrunePendingStops(
    llvm::ArrayRef<ProcessSP> members, std::vector<ProcessSP> &timed_out,
    std::vector<ProcessSP> &still_stopping) {
  const auto now = std::chrono::steady_clock::now();
  llvm::erase_if(m_pending_stops, [&](const PendingStop &pending) {
    ProcessSP process_sp = pending.process_wp.lock();
    if (!process_sp || !llvm::is_contained(members, process_sp) ||
        process_sp->IsStoppedForUser())
      return true;
    // The stop has arrived. Give LLDB time to finish publishing it.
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
  // Leave plug-in operations and single-process errors to Process::Resume().
  if (IsOnPrivateStateThread(members) || members.size() < 2 ||
      !llvm::is_contained(members, initiator.shared_from_this()) ||
      !initiator.IsStoppedAndUnlocked())
    return std::nullopt;

  std::vector<ProcessSP> timed_out;
  std::vector<ProcessSP> still_stopping;
  std::vector<ProcessSP> to_resume;
  bool waiting = false;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    if (m_resuming)
      return Status::FromErrorString(g_resume_refused);
    PrunePendingStops(members, timed_out, still_stopping);
    // A publishing member may still be recording or labeling peer stops.
    waiting = !m_pending_stops.empty() ||
              llvm::any_of(members, [](const ProcessSP &process_sp) {
                return process_sp->IsPublishingStop();
              });
    if (!waiting) {
      m_resuming = true;
      // A later stop belongs to the next user command. Don't resume past it.
      for (const ProcessSP &process_sp : members)
        if (process_sp.get() == &initiator || process_sp->IsStoppedForUser())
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
  FinishGroupResume(initiator, error.Fail() ? llvm::ArrayRef(resumed_peers)
                                            : llvm::ArrayRef<ProcessSP>());
  return error;
}

Status TargetGroupWithRunControl::ResumeMembers(
    Process &initiator, llvm::ArrayRef<ProcessSP> to_resume,
    std::vector<ProcessSP> &resumed_peers) {
  for (const ProcessSP &process_sp : to_resume) {
    const bool is_initiator = process_sp.get() == &initiator;
    // Skip a peer that started running since, and leave expression
    // evaluation undisturbed.
    if (!is_initiator && (!process_sp->IsStoppedForUser() ||
                          process_sp->GetModIDRef().IsRunningExpression()))
      continue;
    // Process::Resume() would reject this as a nested group resume.
    Status error = process_sp->ResumeSingleProcess();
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
  if (!peers_to_stop.empty()) {
    // Give user stops precedence over the rollback as the reason for a sync.
    HandleStopsDuringResume();
    InterruptPeers(initiator, peers_to_stop);
  }
  // More stops can arrive while we send interrupts. Keep the resume in
  // progress until every stop has interrupted its peers, so that another
  // resume cannot start first.
  std::unique_lock<std::mutex> lock(m_run_mutex);
  while (!m_stops_during_resume.empty()) {
    lock.unlock();
    HandleStopsDuringResume();
    lock.lock();
  }
  m_resuming = false;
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
