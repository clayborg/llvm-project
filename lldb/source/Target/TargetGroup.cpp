//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/TargetGroup.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Interpreter/OptionValueProperties.h"
#include "lldb/Interpreter/OptionValueUInt64.h"
#include "lldb/Target/ExecutionContext.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/TargetGroupList.h"
#include "lldb/Target/TargetList.h"
#include "lldb/Target/ThreadList.h"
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
TargetGroupCPUAndAccelerators::ValidateTargetAddition(const TargetSP &target_sp,
                                                      Role role) const {
  if (target_sp->GetFirstTargetGroupOfType<TargetGroupWithRunControl>())
    return llvm::createStringError(
        "target already belongs to a run control group");
  switch (role) {
  case Role::CPU:
    if (!GetTargets().empty())
      return llvm::createStringError(
          "the CPU target must be the first target in the group");
    break;
  case Role::Accelerator:
    if (!GetCPUTarget())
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

std::vector<ProcessSP> TargetGroupCPUAndAccelerators::GetResumeOrder() const {
  // A plug-in breakpoint on the CPU can wait for an accelerator to
  // resume. Start the accelerators first to avoid that deadlock.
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

enum TargetGroupSyncMode { eSyncAuto, eSyncEnabled, eSyncDisabled };

static constexpr OptionEnumValueElement g_sync_modes[] = {
    {eSyncAuto, "auto", "Use the GPU server plug-in's default."},
    {eSyncEnabled, "enabled", "Stop and resume group members together."},
    {eSyncDisabled, "disabled", "Control each group member independently."},
};

#define LLDB_PROPERTIES_target_group
#include "TargetProperties.inc"

enum {
#define LLDB_PROPERTIES_target_group
#include "TargetPropertiesEnum.inc"
};

/// Resolve the selected target's group before falling back to this
/// debugger's defaults. A target can have only one run-control group.
class TargetGroupWithRunControl::TargetGroupOptionValueProperties final
    : public Cloneable<TargetGroupOptionValueProperties,
                       OptionValueProperties> {
public:
  TargetGroupOptionValueProperties() : Cloneable("target-group") {}

  const Property *
  GetPropertyAtIndex(size_t idx,
                     const ExecutionContext *exe_ctx) const override {
    Target *target = exe_ctx ? exe_ctx->GetTargetPtr() : nullptr;
    if (target) {
      std::shared_ptr<TargetGroupWithRunControl> group_sp =
          target->GetFirstTargetGroupOfType<TargetGroupWithRunControl>();
      if (group_sp)
        return group_sp->m_settings_sp->GetPropertyAtIndex(idx);
    }
    return ProtectedGetPropertyAtIndex(idx);
  }
};

OptionValuePropertiesSP TargetGroupWithRunControl::CreateDefaultSettings() {
  auto settings_sp = std::make_shared<TargetGroupOptionValueProperties>();
  settings_sp->Initialize(g_target_group_properties);
  settings_sp->GetPropertyAtIndexAsOptionValueUInt64(ePropertyStopTimeout)
      ->SetMaximumValue(UINT32_MAX);
  return settings_sp;
}

void TargetGroupWithRunControl::InitializeSettings(Debugger &debugger) {
  OptionValuePropertiesSP defaults_sp =
      debugger.GetValueProperties()->GetSubProperty(nullptr, "target-group");
  m_settings_sp = std::static_pointer_cast<OptionValueProperties>(
      defaults_sp->DeepCopy(defaults_sp->GetParent()));

  // A client can retain an option after the group is deleted.
  std::weak_ptr<TargetGroupWithRunControl> group_wp =
      std::static_pointer_cast<TargetGroupWithRunControl>(shared_from_this());
  auto changed = [group_wp] {
    if (std::shared_ptr<TargetGroupWithRunControl> group_sp = group_wp.lock())
      group_sp->SettingsChanged();
  };
  m_settings_sp->SetValueChangedCallback(ePropertySyncEnabled, changed);
  m_settings_sp->SetValueChangedCallback(ePropertyStopTimeout, changed);
  SettingsChanged();
}

void TargetGroupWithRunControl::SettingsChanged() {
  const TargetGroupSyncMode mode =
      m_settings_sp
          ->GetPropertyAtIndexAs<TargetGroupSyncMode>(ePropertySyncEnabled)
          .value_or(eSyncAuto);
  std::lock_guard<std::mutex> lock(m_run_mutex);
  m_sync_enabled =
      mode == eSyncAuto ? std::nullopt : std::optional(mode == eSyncEnabled);
  m_stop_timeout = std::chrono::seconds(
      m_settings_sp->GetPropertyAtIndexAs<uint64_t>(ePropertyStopTimeout)
          .value_or(0));
}

bool TargetGroupWithRunControl::IsRunControlEnabled() const {
  std::lock_guard<std::mutex> lock(m_run_mutex);
  return m_sync_enabled.value_or(m_default_sync_enabled);
}

void TargetGroupWithRunControl::SetDefaultSyncEnabled(bool enabled) {
  std::lock_guard<std::mutex> lock(m_run_mutex);
  m_default_sync_enabled = enabled;
}

TargetGroupWithRunControl::TargetGroupWithRunControl(
    TargetGroupList &group_list, llvm::StringRef description)
    : Base(group_list, description) {}

static constexpr const char *g_resume_refused =
    "cannot resume until all target group members have stopped";

/// Use the same index as "target list".
static std::string GetTargetName(Target &target) {
  const uint32_t index = target.GetDebugger().GetTargetList().GetIndexOfTarget(
      target.shared_from_this());
  if (index == UINT32_MAX)
    return "a target";
  return llvm::formatv("target #{0}", index).str();
}

// An expression can run on behalf of a process stopped for the user.
static bool IsFullyStopped(const ProcessSP &process) {
  return process->IsStoppedForUser() &&
         !process->GetModIDRef().IsRunningExpression();
}

// A plug-in can resume the GPU from the CPU's private state thread.
// Check every member to keep that resume local to the GPU.
static bool IsOnPrivateStateThread(llvm::ArrayRef<ProcessSP> members) {
  return llvm::any_of(members, [](const ProcessSP &process_sp) {
    return process_sp->CurrentThreadIsPrivateStateThread();
  });
}

bool TargetGroupWithRunControl::IsActive() const {
  std::lock_guard<std::mutex> lock(m_run_mutex);
  return m_state != State::Stopped;
}

std::shared_ptr<TargetGroupWithRunControl>
TargetGroupWithRunControl::GetActiveGroup(Process &process) {
  std::shared_ptr<TargetGroupWithRunControl> group_sp =
      process.GetTarget()
          .GetFirstTargetGroupOfType<TargetGroupWithRunControl>();
  return group_sp && group_sp->IsActive() ? group_sp : nullptr;
}

//===----------------------------------------------------------------------===//
// Group stop
//===----------------------------------------------------------------------===//

void TargetGroupWithRunControl::RequestStop(std::unique_lock<std::mutex> &lock,
                                            Process &process,
                                            llvm::ArrayRef<ProcessSP> members) {
  assert(lock.owns_lock());
  if (m_stop)
    return;
  m_stop = GroupStop{process.GetTarget().shared_from_this()};
  if (m_state == State::Running)
    StopGroup(lock, members);
}

void TargetGroupWithRunControl::StopGroup(std::unique_lock<std::mutex> &lock,
                                          llvm::ArrayRef<ProcessSP> members) {
  assert(lock.owns_lock() && m_stop);
  TargetSP target_sp = m_stop->initiating_target.lock();
  // An immediate reply must see Stopping. Leave the deadline unset
  // until the last send so a new run cannot overtake it.
  m_state = State::Stopping;

  // Snapshot the setting once so changing it affects only future stops.
  std::chrono::seconds timeout = m_stop_timeout;
  const bool use_peer_timeout = timeout.count() == 0;
  lock.unlock();

  for (const ProcessSP &peer : members) {
    if (peer->IsStoppedForUser() || peer->IsPublishingStop())
      continue;
    if (use_peer_timeout)
      timeout = std::max(timeout, peer->GetInterruptTimeout());
    if (!peer->GetModIDRef().IsRunningExpression())
      peer->InterruptSingleProcess();
  }
  if (target_sp)
    target_sp->GetDebugger().GetTargetList().SetSelectedTarget(target_sp);

  lock.lock();
  m_stop->deadline = std::chrono::steady_clock::now() + timeout;
  FinishStopIfReady(members);
}

void TargetGroupWithRunControl::FinishStopIfReady(
    llvm::ArrayRef<ProcessSP> members, Process *publishing) {
  assert(m_state == State::Stopping && m_stop);
  // A peer can reply before StopGroup finishes sending interrupts.
  // Let StopGroup check again once it has set the deadline.
  if (!m_stop->deadline)
    return;

  // Don't finish a group stop until every member is stopped. We can count
  // the process publishing this stop, but other members may still need
  // m_stop to determine their stop reasons.
  for (const ProcessSP &member : members)
    if (member.get() != publishing && !IsFullyStopped(member))
      return;

  m_stop.reset();
  m_state = State::Stopped;
}

bool TargetGroupWithRunControl::HandleInterrupt(Process &process) {
  std::shared_ptr<TargetGroupWithRunControl> group_sp = GetActiveGroup(process);
  if (!group_sp)
    return false;
  const std::vector<ProcessSP> members = group_sp->GetResumeOrder();
  if (IsOnPrivateStateThread(members))
    return false;
  std::unique_lock<std::mutex> lock(group_sp->m_run_mutex);
  if (group_sp->m_state == State::Stopped)
    return false;
  group_sp->RequestStop(lock, process, members);
  return true;
}

void TargetGroupWithRunControl::ProcessDidStop(Process &process,
                                               bool interrupted) {
  std::shared_ptr<TargetGroupWithRunControl> group_sp = GetActiveGroup(process);
  // Initial stops and stops intercepted by another listener are local.
  if (!group_sp || process.GetResumeID() == 0 ||
      process.IsHijackedForEvent(Process::eBroadcastBitStateChanged))
    return;
  const std::vector<ProcessSP> members = group_sp->GetResumeOrder();
  if (IsOnPrivateStateThread(members))
    return;

  std::unique_lock<std::mutex> lock(group_sp->m_run_mutex);
  if (group_sp->m_state == State::Stopped)
    return;
  if (group_sp->m_state != State::Stopping) {
    group_sp->RequestStop(lock, process, members);
    return;
  }

  // Any final stop counts. Only a peer stopped by our interrupt should
  // report a target sync.
  TargetSP target_sp = group_sp->m_stop->initiating_target.lock();
  group_sp->FinishStopIfReady(members, &process);
  lock.unlock();
  if (interrupted && target_sp && target_sp.get() != &process.GetTarget())
    process.GetThreadList().SetTargetSyncStopInfo(target_sp);
}

void TargetGroupWithRunControl::ProcessDidRestart(Process &process) {
  std::shared_ptr<TargetGroupWithRunControl> group_sp = GetActiveGroup(process);
  if (!group_sp || process.GetModIDRef().IsRunningExpression())
    return;
  {
    std::lock_guard<std::mutex> lock(group_sp->m_run_mutex);
    if (group_sp->m_state != State::Stopping)
      return;
  }
  // The process may have ignored the interrupt while evaluating a
  // breakpoint condition.
  process.InterruptSingleProcess();
}

//===----------------------------------------------------------------------===//
// Group resume
//===----------------------------------------------------------------------===//

Status
TargetGroupWithRunControl::TryBeginResume(llvm::ArrayRef<ProcessSP> members,
                                          bool synchronize) {
  std::unique_lock<std::mutex> lock(m_run_mutex);
  if (m_state == State::Resuming || (m_stop && !m_stop->deadline))
    return Status::FromErrorString(g_resume_refused);

  if (!synchronize && m_state == State::Stopped)
    return {};

  const ProcessSP *first_not_fully_stopped =
      llvm::find_if_not(members, IsFullyStopped);
  if (first_not_fully_stopped != members.end()) {
    // A peer publishing its stop has already responded. Give it time to
    // finish assigning stop reasons even if the deadline has expired.
    if (!m_stop || (*first_not_fully_stopped)->IsPublishingStop() ||
        std::chrono::steady_clock::now() < *m_stop->deadline)
      return Status::FromErrorString(g_resume_refused);

    // Only an explicit opt-out allows an independent resume after timeout.
    if (synchronize) {
      lock.unlock();
      return Status::FromErrorStringWithFormatv(
          "Group stop timed out waiting for {0}. Wait for its stop or use "
          "'settings set target-group.sync-enabled disabled' to resume "
          "independently",
          GetTargetName((*first_not_fully_stopped)->GetTarget()));
    }
  }

  m_stop.reset();
  m_state = synchronize ? State::Resuming : State::Stopped;
  return {};
}

Status TargetGroupWithRunControl::Resume(Process &process) {
  const bool synchronize = IsRunControlEnabled();
  if (!synchronize && !IsActive())
    return process.ResumeSingleProcess();

  const std::vector<ProcessSP> members = GetResumeOrder();
  if (IsOnPrivateStateThread(members) ||
      !llvm::is_contained(members, process.shared_from_this()))
    return process.ResumeSingleProcess();
  if (Status error = TryBeginResume(members, synchronize); error.Fail())
    return error;
  if (!synchronize)
    return process.ResumeSingleProcess();

  Status result;
  TargetSP failed_target_sp;
  for (const ProcessSP &member : members) {
    result = member->ResumeSingleProcess();
    if (result.Fail()) {
      failed_target_sp = member->GetTarget().shared_from_this();
      if (member.get() != &process)
        result = Status::FromErrorStringWithFormatv(
            "failed to resume {0}: {1}", GetTargetName(*failed_target_sp),
            result.AsCString());
      break;
    }
  }

  // Every member was stopped at entry. If a start failed, the ordinary
  // group stop interrupts just the members that have started running.
  std::unique_lock<std::mutex> lock(m_run_mutex);
  if (failed_target_sp && !m_stop)
    m_stop = GroupStop{failed_target_sp};
  if (m_stop)
    StopGroup(lock, members);
  else
    m_state = State::Running;
  return result;
}
