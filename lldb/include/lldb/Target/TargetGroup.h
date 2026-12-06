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

/// One group stop. Each peer holds the request it must stop for until it
/// delivers a stop or the group releases the request.
struct GroupStopRequest {
  explicit GroupStopRequest(const lldb::TargetSP &initiator)
      : initiator_wp(initiator) {}

  /// The member whose public stop started the group stop. The peers'
  /// eStopReasonTargetSync stop infos name it.
  const lldb::TargetWP initiator_wp;
};

/// What a member's delivered public stop is to its group
/// (TargetGroup::DidStopPublicly).
enum class PublicStopKind {
  /// A stop with a reason of its own, or a user's interrupt.
  Independent,
  /// Only the group's interrupt stopped the member.
  GroupOnly,
  /// The first stop after the member's process connected. The group records
  /// it, but it starts no group stop.
  Connect,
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
  /// Hooks that Process calls on public transitions of a member, so that a
  /// group can stop and resume its members together. Process calls them only
  /// for the group Target::GetRunControlGroup returns. See
  /// TargetGroupCPUAndAccelerators for the all-stop policy.
  /// @{

  /// True if Process should call this group's run-control hooks.
  virtual bool ProvidesRunControl() const { return false; }

  /// Called when \p member's stop is delivered publicly, from
  /// Process::ProcessEventData::DoOnRemoval or, for a user halt, from
  /// Process::Halt. For a stop delivered by DoOnRemoval, its breakpoint
  /// actions and stop hooks have already run, with the other members still
  /// running, since they can restart the stop. Records the delivery
  /// (Process::DidDeliverPublicStop) under the lock the group decides with.
  /// Runs on the thread that pulled the event and must not block.
  ///
  /// \param[in] kind
  ///     What the stop is to the group: PublicStopKind::GroupOnly if only the
  ///     group's interrupt stopped \p member, PublicStopKind::Connect for the
  ///     first stop after \p member's process connected.
  ///
  /// \return
  ///     False, without recording the delivery, if \p kind is GroupOnly and
  ///     the group stop it was for has ended. The caller restarts the stop.
  virtual bool DidStopPublicly(Target &member, PublicStopKind kind);

  /// Called from Process::Resume and Process::ResumeSynchronous before
  /// \p member resumes. Decides whether this resume ends the current group
  /// stop, which it does if \p member has reported its stop, but leaves the
  /// group stop in place until DidResumePublicly.
  ///
  /// \return
  ///     True if this resume ends the group stop. DidResumePublicly must then
  ///     follow the resume.
  virtual bool WillResumePublicly(Target &member) { return false; }

  /// Called after the resume of \p member for which WillResumePublicly
  /// returned true. If \p member resumed, ends the group stop and resumes the
  /// other members that have reported their stops; a peer that fails to
  /// resume is a warning, not \p member's error. If it did not resume, the
  /// group stop stays as it was.
  virtual void DidResumePublicly(Target &member, bool resumed) {}

  /// True if there is no active request or every member has reported its
  /// stop. A member blocked on a peer is excluded from this wait.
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
  /// The first public stop asks the other members to stop. A peer stopped
  /// solely by the group reports eStopReasonTargetSync. If the group interrupt
  /// races a user breakpoint, its normal breakpoint actions run.
  /// A member has reported its stop when it is at a delivered stop
  /// (Process::IsAtDeliveredStop). Continuing a member that has reported
  /// releases the request and resumes the peers that have reported. A queued
  /// group-only stop restarts on delivery if no request holds that process.
  ///
  /// The group decides under m_run_mutex. A decision that reads a process's
  /// state (Process::IsAtDeliveredStop, GetActiveGroupStopRequest) is made in
  /// the same critical section that records that process's delivery, so a
  /// resume and a delivery cannot interleave. The lock order is m_run_mutex,
  /// then the TargetGroupList membership mutex (GetLiveProcesses), then
  /// Process::m_group_stop_mutex; membership operations never take
  /// m_run_mutex. The group asks processes to stop while holding m_run_mutex,
  /// which only queues their interrupts, and resumes and selects them only
  /// after releasing it.
  /// @{
  /// True if run control is on for the current run (WillConnectAccelerator).
  bool ProvidesRunControl() const override { return m_run_control; }
  bool DidStopPublicly(Target &member, PublicStopKind kind) override;
  bool WillResumePublicly(Target &member) override;
  void DidResumePublicly(Target &member, bool resumed) override;
  bool AllMembersReportedStop() override;

  /// Called before an accelerator target's process connects. The first call
  /// for a CPU process starts a new run: it reads target.group-stop-peers
  /// from the CPU target, and drops the group stop the previous run ended in.
  /// The setting stays fixed for the run, so that the group and the GPU
  /// plug-ins agree on who stops the CPU.
  ///
  /// \return
  ///     True if run control is on for this run.
  bool WillConnectAccelerator();
  /// @}

private:
  friend class TargetGroupList;

  TargetGroupCPUAndAccelerators(TargetGroupList &group_list,
                                llvm::StringRef description);

  llvm::Error ValidateTargetAddition(const lldb::TargetSP &target_sp,
                                     Role role) const override;

  /// Start a group stop with \p initiator's stop, and ask every peer to stop.
  /// Requires m_run_mutex.
  void StartGroupStopLocked(Target &initiator);

  /// Run-control state, guarded by its own mutex rather than the
  /// TargetGroupList membership mutex.
  mutable std::mutex m_run_mutex;
  /// The unique ID of the CPU process of the current run, or 0.
  uint32_t m_run_cpu_process_id = 0;
  /// Run control is on for the current run (WillConnectAccelerator).
  std::atomic<bool> m_run_control{false};
  /// The group stop in progress, from the first member's public stop to the
  /// next public resume of a member that reported its stop, or null.
  lldb::GroupStopRequestSP m_request;

  /// A member's public resume that ends m_request once it has resumed.
  struct PendingResume {
    lldb::GroupStopRequestSP request;
    lldb::TargetWP member_wp;
  };
  /// Set from WillResumePublicly to DidResumePublicly. A stop of the member
  /// reported in between cancels it, and the group stop stays in place.
  std::optional<PendingResume> m_pending_resume;
};

} // namespace lldb_private

#endif // LLDB_TARGET_TARGETGROUP_H
