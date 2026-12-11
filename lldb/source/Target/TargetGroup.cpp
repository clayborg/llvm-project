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

std::vector<ProcessSP> TargetGroup::GetLiveProcesses() const {
  std::vector<ProcessSP> processes;
  for (const TargetSP &target_sp : GetTargets()) {
    ProcessSP process_sp = target_sp->GetProcessSP();
    if (process_sp && process_sp->IsAlive())
      processes.push_back(std::move(process_sp));
  }
  return processes;
}

//===----------------------------------------------------------------------===//
// TargetGroupCPUAndAccelerators run control
//===----------------------------------------------------------------------===//

void TargetGroupCPUAndAccelerators::WillConnectAccelerator() {
  TargetSP cpu_target_sp = GetCPUTarget();
  ProcessSP cpu_process_sp =
      cpu_target_sp ? cpu_target_sp->GetProcessSP() : nullptr;
  const uint32_t cpu_process_id =
      cpu_process_sp ? cpu_process_sp->GetUniqueID() : 0;
  std::lock_guard<std::mutex> guard(m_run_mutex);
  if (cpu_process_id != 0 && cpu_process_id == m_run_cpu_process_id)
    return;
  m_run_cpu_process_id = cpu_process_id;
  m_run_control = cpu_target_sp && cpu_target_sp->GetGroupStopPeers();
  // The previous run's processes, and any group stop it ended in, are gone. A
  // process that is still alive must not keep holding that group stop.
  for (const ProcessSP &process_sp : GetLiveProcesses())
    process_sp->ClearGroupStopRequest();
  m_request_sp.reset();
  m_pending_resume_wp.reset();
}

void TargetGroupCPUAndAccelerators::StartGroupStopLocked(Target &initiator) {
  m_request_sp =
      std::make_shared<GroupStopRequest>(initiator.shared_from_this());
  LLDB_LOG(GetLog(LLDBLog::Process), "target group: stop started by target {0}",
           initiator.GetTargetSessionName());
  for (const ProcessSP &process_sp : GetLiveProcesses())
    process_sp->RequestGroupStop(m_request_sp);
}

bool TargetGroupCPUAndAccelerators::DidStopPublicly(Target &member,
                                                    PublicStopKind kind) {
  ProcessSP process_sp = member.GetProcessSP();
  if (!process_sp)
    return true;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    // Stale group-only stop: its group stop ended and no newer one holds the
    // member. The caller restarts it.
    if (kind == PublicStopKind::GroupOnly &&
        !process_sp->GetActiveGroupStopRequest())
      return false;
    // Recorded under m_run_mutex, so a resume that ends the group stop either
    // includes this member or this stop starts the next group stop.
    process_sp->MarkStopDelivered();
    if (m_pending_resume_wp.lock().get() == &member)
      m_pending_resume_wp.reset(); // Its own resume no longer ends the stop.
    if (m_request_sp) {
      // Hold a member that connected during the group stop, or whose resume
      // this stop cancelled, as well.
      process_sp->RequestGroupStop(m_request_sp);
      return true;
    }
    if (kind == PublicStopKind::Initial)
      return true;
    StartGroupStopLocked(member);
  }
  member.GetDebugger().GetTargetList().SetSelectedTarget(
      member.shared_from_this());
  return true;
}

bool TargetGroupCPUAndAccelerators::WillResumePublicly(Target &member) {
  ProcessSP member_process_sp = member.GetProcessSP();
  if (!member_process_sp)
    return false;
  std::lock_guard<std::mutex> guard(m_run_mutex);
  // Only a member that has reported its stop can end the group stop, and only
  // one resume at a time; any other resume keeps its request.
  if (!m_request_sp || !m_pending_resume_wp.expired() ||
      !member_process_sp->IsAtDeliveredStop())
    return false;
  m_pending_resume_wp = member.shared_from_this();
  return true;
}

void TargetGroupCPUAndAccelerators::DidResumePublicly(Target &member,
                                                      bool resumed) {
  std::vector<ProcessSP> peers;
  {
    std::lock_guard<std::mutex> guard(m_run_mutex);
    // A stop of the member in between cancelled the pending resume.
    if (m_pending_resume_wp.lock().get() != &member)
      return;
    m_pending_resume_wp.reset();
    if (!resumed)
      return;
    // The CPU is the first member, so it resumes before any accelerator and
    // is running by the time an accelerator needs it. Queued stops are left
    // to DoOnRemoval.
    LLDB_LOG(GetLog(LLDBLog::Process),
             "target group: stop ended by resuming target {0}",
             member.GetTargetSessionName());
    for (const ProcessSP &process_sp : GetLiveProcesses()) {
      process_sp->ClearGroupStopRequest();
      if (&process_sp->GetTarget() != &member &&
          process_sp->IsAtDeliveredStop())
        peers.push_back(process_sp);
    }
    m_request_sp.reset();
  }

  for (const ProcessSP &process_sp : peers) {
    // A newer group stop holds this peer. If one starts after this check, the
    // peer's resume interrupts itself.
    if (process_sp->GetActiveGroupStopRequest())
      continue;
    Status error = process_sp->ResumeThisProcessOnly();
    if (error.Fail())
      Debugger::ReportWarning(
          llvm::formatv("failed to resume target {0} with the group: {1}",
                        process_sp->GetTarget().GetTargetSessionName(), error)
              .str(),
          member.GetDebugger().GetID());
  }
}

bool TargetGroupCPUAndAccelerators::AllMembersReportedStop() {
  std::lock_guard<std::mutex> guard(m_run_mutex);
  if (!m_request_sp)
    return true;
  for (const ProcessSP &process_sp : GetLiveProcesses())
    if (!process_sp->IsBlockedOnPeer() && !process_sp->IsAtDeliveredStop())
      return false;
  return true;
}
