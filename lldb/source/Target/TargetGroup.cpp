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
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <cassert>

using namespace lldb;
using namespace lldb_private;

char TargetGroup::ID;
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

bool TargetGroup::DidStopPublicly(Target &member, PublicStopKind kind) {
  if (ProcessSP process_sp = member.GetProcessSP())
    process_sp->DidDeliverPublicStop();
  return true;
}

std::vector<ProcessSP> TargetGroup::GetLiveProcesses() const {
  std::vector<ProcessSP> processes;
  for (const TargetSP &target_sp : GetTargets())
    if (ProcessSP process_sp = target_sp->GetProcessSP();
        process_sp && process_sp->IsAlive())
      processes.push_back(std::move(process_sp));
  return processes;
}

//===----------------------------------------------------------------------===//
// TargetGroupCPUAndAccelerators run control
//===----------------------------------------------------------------------===//

bool TargetGroupCPUAndAccelerators::WillConnectAccelerator() {
  TargetSP cpu_target_sp = GetCPUTarget();
  ProcessSP cpu_process_sp =
      cpu_target_sp ? cpu_target_sp->GetProcessSP() : nullptr;
  const uint32_t cpu_process_id =
      cpu_process_sp ? cpu_process_sp->GetUniqueID() : 0;
  std::lock_guard<std::mutex> guard(m_run_mutex);
  if (cpu_process_id != 0 && cpu_process_id == m_run_cpu_process_id)
    return m_run_control;
  m_run_cpu_process_id = cpu_process_id;
  m_run_control = cpu_target_sp && cpu_target_sp->GetGroupStopPeers();
  // A group stop that the previous run ended in was never resumed. Its
  // processes are gone, and the new run's hold no request.
  m_request.reset();
  m_pending_resume.reset();
  return m_run_control;
}

void TargetGroupCPUAndAccelerators::StartGroupStopLocked(Target &initiator) {
  m_request = std::make_shared<GroupStopRequest>(initiator.shared_from_this());
  LLDB_LOG(GetLog(LLDBLog::Process), "target group: stop started by target {0}",
           initiator.GetTargetSessionName());
  for (const ProcessSP &process_sp : GetLiveProcesses())
    if (&process_sp->GetTarget() != &initiator)
      process_sp->RequestGroupStop(m_request);
}

bool TargetGroupCPUAndAccelerators::DidStopPublicly(Target &member,
                                                    PublicStopKind kind) {
  ProcessSP member_process_sp = member.GetProcessSP();
  if (!member_process_sp)
    return true;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    // The group stop the interrupt was for has ended, and no newer one holds
    // the member, as ShouldBroadcastEvent defines a stale group-only stop.
    if (kind == PublicStopKind::GroupOnly &&
        !member_process_sp->GetActiveGroupStopRequest())
      return false;
    // Record the delivery under m_run_mutex, so that a resume that ends the
    // group stop either sees it and resumes this member, or does not, and this
    // stop then starts the next group stop.
    member_process_sp->DidDeliverPublicStop();
    // The member whose resume was to end the group stop stopped again before
    // the group resumed the others. This stop is its report for the same
    // group stop, which stays in place.
    if (m_pending_resume && m_pending_resume->member_wp.lock().get() == &member)
      m_pending_resume.reset();
    // A process's first stop after it connected never starts a group stop, so
    // connecting never interrupts the CPU. With a group stop in progress, it
    // is the member's report for it, as any other stop is.
    if (kind == PublicStopKind::Connect || m_request)
      return true;
    StartGroupStopLocked(member);
  }
  // Select the member whose stop started the group stop, so that its stop is
  // the one printed in full.
  member.GetDebugger().GetTargetList().SetSelectedTarget(
      member.shared_from_this());
  return true;
}

bool TargetGroupCPUAndAccelerators::WillResumePublicly(Target &member) {
  ProcessSP member_process_sp = member.GetProcessSP();
  if (!member_process_sp)
    return false;
  std::lock_guard<std::mutex> guard(m_run_mutex);
  // Only resuming a member that has reported its stop ends the group stop.
  // Any other resume, such as one from a breakpoint callback while the
  // member's stop is being delivered, leaves it in place, and the member is
  // interrupted again if the group stop is still waiting for it. While one
  // member's resume is ending the group stop, another member's resume does
  // not end it either: that member still holds the request, so its resume
  // interrupts itself.
  if (!m_request || m_pending_resume || !member_process_sp->IsAtDeliveredStop())
    return false;
  m_pending_resume = PendingResume{m_request, member.shared_from_this()};
  return true;
}

void TargetGroupCPUAndAccelerators::DidResumePublicly(Target &member,
                                                      bool resumed) {
  std::vector<ProcessSP> peers;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    // DidStopPublicly cancelled the pending resume.
    if (!m_pending_resume ||
        m_pending_resume->member_wp.lock().get() != &member)
      return;
    GroupStopRequestSP request = std::move(m_pending_resume->request);
    m_pending_resume.reset();
    if (!resumed || request != m_request)
      return;

    // Resume the peers whose stops have been delivered. Leave queued events
    // to DoOnRemoval, where independent breakpoints still run their actions.
    // The CPU is the group's first member, so it resumes before any
    // accelerator and can service hostcalls before a wave runs.
    LLDB_LOG(GetLog(LLDBLog::Process),
             "target group: stop ended by resuming target {0}",
             member.GetTargetSessionName());
    for (const ProcessSP &process_sp : GetLiveProcesses()) {
      process_sp->ClearGroupStopRequest();
      if (&process_sp->GetTarget() != &member &&
          process_sp->IsAtDeliveredStop())
        peers.push_back(process_sp);
    }
    m_request.reset();
  }

  for (const ProcessSP &process_sp : peers) {
    // The member stopped again and started a newer group stop, which holds
    // this peer. If that happens after this check, the peer's resume
    // interrupts itself for it.
    if (process_sp->GetActiveGroupStopRequest())
      continue;
    if (Status error = process_sp->ResumeForGroup(); error.Fail())
      Debugger::ReportWarning(
          llvm::formatv("failed to resume target {0} with the group: {1}",
                        process_sp->GetTarget().GetTargetSessionName(), error)
              .str(),
          member.GetDebugger().GetID());
  }
}

bool TargetGroupCPUAndAccelerators::AllMembersReportedStop() {
  std::lock_guard<std::mutex> guard(m_run_mutex);
  if (!m_request)
    return true;
  for (const ProcessSP &process_sp : GetLiveProcesses())
    if (!process_sp->IsBlockedOnPeer() && !process_sp->IsAtDeliveredStop())
      return false;
  return true;
}
