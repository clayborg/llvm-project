//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TARGET_TARGETGROUP_H
#define LLDB_TARGET_TARGETGROUP_H

#include "lldb/lldb-forward.h"
#include "lldb/lldb-private-enumerations.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ExtensibleRTTI.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace lldb_private {

class TargetGroupList;

/// One group stop, held by each member until the group releases it.
struct GroupStopRequest {
  explicit GroupStopRequest(const lldb::TargetSP &initiator_sp)
      : initiator_wp(initiator_sp) {}

  /// The member whose stop started it, named by the peers' TargetSync stops.
  const lldb::TargetWP initiator_wp;
};

/// A group of related targets and the roles they play in that relationship.
///
/// Target::Destroy() automatically removes a target from all its groups;
/// clients do not need to remove memberships during target destruction.
class TargetGroup : public llvm::RTTIExtends<TargetGroup, llvm::RTTIRoot>,
                    public std::enable_shared_from_this<TargetGroup> {
public:
  static char ID;

  /// Describes the part a target plays in this group.
  enum class Role {
    CPU,
    Accelerator,
  };

  /// Target groups have identity and maintain backlinks in their member
  /// targets, so they cannot be copied or moved. Create one with
  /// Debugger::GetTargetGroupList().CreateTargetGroup().
  TargetGroup(const TargetGroup &) = delete;
  TargetGroup &operator=(const TargetGroup &) = delete;
  TargetGroup(TargetGroup &&) = delete;
  TargetGroup &operator=(TargetGroup &&) = delete;
  ~TargetGroup() override;

  llvm::StringRef GetDescription() const { return m_description; }

  /// Add \p target_sp to the group with \p role. Adding an existing member
  /// succeeds only when its role matches \p role.
  llvm::Error AddTarget(const lldb::TargetSP &target_sp, Role role);

  /// Remove \p target_sp from the group.
  bool RemoveTarget(const lldb::TargetSP &target_sp);

  /// Return the role assigned to \p target_sp, if it is a member.
  std::optional<Role> GetRole(const lldb::TargetSP &target_sp) const;

  /// Return every target in the group.
  std::vector<lldb::TargetSP> GetTargets() const;

  /// Return targets whose role is \p role.
  std::vector<lldb::TargetSP> GetTargets(Role role) const;

  /// \name Run control
  ///
  /// Hooks Process calls on a member's public stops and resumes, only for the
  /// group Target::GetRunControlGroup returns, which is one whose
  /// ProvidesRunControl() is true. See TargetGroupCPUAndAccelerators.
  /// @{
  virtual bool ProvidesRunControl() const { return false; }

  /// \p member's stop was delivered publicly, after its breakpoint actions
  /// and stop hooks ran (DoOnRemoval), or by Process::Halt. Records the
  /// delivery (Process::MarkStopDelivered). Must not block.
  ///
  /// \return
  ///     False, without recording it, for a GroupOnly stop whose group stop
  ///     has ended. The caller restarts it.
  virtual bool DidStopPublicly(Target &member, PublicStopKind kind) {
    return true;
  }

  /// Before a public resume of \p member. True if the resume ends the group
  /// stop; DidResumePublicly then follows the resume.
  virtual bool WillResumePublicly(Target &member) { return false; }

  /// After the resume WillResumePublicly ended the group stop for. If
  /// \p resumed, resumes the members that reported their stops; otherwise the
  /// group stop stays.
  virtual void DidResumePublicly(Target &member, bool resumed) {}

  /// True if no group stop is active or every member has reported its stop.
  virtual bool AllMembersReportedStop() { return true; }

  /// The live processes of the group's targets: its members for run control.
  std::vector<lldb::ProcessSP> GetLiveProcesses() const;

  /// @}

protected:
  TargetGroup(TargetGroupList &group_list, llvm::StringRef description);

  /// Validate a new membership while the membership lock is held. Success
  /// accepts the addition; an error rejects it without modifying the group.
  /// Overrides may inspect existing members through GetTargets or GetRole.
  /// Removing a target is not validated.
  virtual llvm::Error ValidateTargetAddition(const lldb::TargetSP &target_sp,
                                             Role role) const;

private:
  friend class TargetGroupList;

  struct Entry {
    lldb::TargetWP target_wp;
    Role role;
  };

  lldb::DebuggerWP m_debugger_wp;
  std::string m_description;
  std::shared_ptr<std::recursive_mutex> m_mutex;
  /// Targets are weakly held so membership does not extend their lifetime.
  std::vector<Entry> m_entries;
};

/// A group that accepts a CPU target as its first member, followed by
/// accelerator targets.
class TargetGroupCPUAndAccelerators final
    : public llvm::RTTIExtends<TargetGroupCPUAndAccelerators, TargetGroup> {
  using Base = llvm::RTTIExtends<TargetGroupCPUAndAccelerators, TargetGroup>;

public:
  static char ID;

  /// Return the CPU target, or nullptr if the group has no CPU target.
  lldb::TargetSP GetCPUTarget() const;

  /// \name Run control: group all-stop
  ///
  /// A member's public stop starts a group stop: the group asks the others to
  /// stop, and a member stopped only for it reports eStopReasonTargetSync. A
  /// member has reported once it is at a delivered stop
  /// (Process::IsAtDeliveredStop). Resuming a member that has reported ends
  /// the group stop and resumes the others that have. Every member holds the
  /// request until then, so a private resume of one is interrupted again. A
  /// group-only stop that no request holds any more is stale and restarts.
  ///
  /// The group decides under m_run_mutex, in the same critical section that
  /// records a member's delivery. Lock order: m_run_mutex, the TargetGroupList
  /// membership mutex (GetLiveProcesses), Process::m_group_stop_mutex. Under
  /// m_run_mutex the group only queues interrupts; it resumes and selects
  /// members after releasing it.
  /// @{
  bool ProvidesRunControl() const override { return m_run_control; }
  bool DidStopPublicly(Target &member, PublicStopKind kind) override;
  bool WillResumePublicly(Target &member) override;
  void DidResumePublicly(Target &member, bool resumed) override;
  bool AllMembersReportedStop() override;

  /// Called before an accelerator's process connects. The first call for a
  /// CPU process starts a run, which reads target.group-stop-peers once.
  void WillConnectAccelerator();
  /// @}

private:
  friend class TargetGroupList;

  TargetGroupCPUAndAccelerators(TargetGroupList &group_list,
                                llvm::StringRef description);

  llvm::Error ValidateTargetAddition(const lldb::TargetSP &target_sp,
                                     Role role) const override;

  /// Start a group stop with \p initiator's stop. Requires m_run_mutex.
  void StartGroupStopLocked(Target &initiator);

  /// Guards the run-control state below.
  mutable std::mutex m_run_mutex;
  /// The unique ID of the current run's CPU process, or 0.
  uint32_t m_run_cpu_process_id = 0;
  /// Run control is on for the current run.
  std::atomic<bool> m_run_control{false};
  /// The group stop in progress, or null.
  lldb::GroupStopRequestSP m_request_sp;
  /// The member whose resume is ending m_request_sp, from WillResumePublicly to
  /// DidResumePublicly. A stop of that member in between clears it.
  lldb::TargetWP m_pending_resume_wp;
};

} // namespace lldb_private

#endif // LLDB_TARGET_TARGETGROUP_H
