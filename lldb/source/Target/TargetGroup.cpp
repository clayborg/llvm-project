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
  // Count a process that evaluates an expression for the user as stopped.
  // The expression runs it without taking the public run lock, and the
  // group leaves it to the expression.
  if (process.GetModIDRef().IsRunningExpression())
    return true;
  // A breakpoint command can restart the process without taking the
  // public run lock. Check how LLDB finished handling the stop.
  return process.IsStoppedForUser();
}

static constexpr const char *g_resume_refused =
    "cannot resume while the target group is resuming its targets";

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
  std::lock_guard<std::mutex> guard(m_run_mutex);
  m_resume_in_progress = false;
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
    m_resume_in_progress = true;
    m_resume_thread = std::this_thread::get_id();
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
  Status error;
  for (const ProcessSP &process_sp : processes) {
    if (process_sp.get() == &initiator) {
      error = resume(initiator);
      if (error.Fail())
        break;
      continue;
    }
    // Skip running peers and leave expression evaluation undisturbed.
    if (!CountsAsStopped(*process_sp) ||
        process_sp->GetModIDRef().IsRunningExpression())
      continue;
    Status peer_error = resume(*process_sp);
    if (peer_error.Success())
      continue;
    ReportWarning(initiator,
                  llvm::formatv("failed to resume {0} with its target group: "
                                "{1}",
                                GetTargetName(process_sp->GetTarget()),
                                peer_error.AsCString())
                      .str());
  }
  EndResume();
  return error;
}
