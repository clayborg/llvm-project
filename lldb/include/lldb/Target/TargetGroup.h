//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TARGET_TARGETGROUP_H
#define LLDB_TARGET_TARGETGROUP_H

#include "lldb/Utility/Status.h"
#include "lldb/lldb-forward.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ExtensibleRTTI.h"

#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace lldb_private {

class TargetGroupList;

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

/// Stop and resume the live processes of a target group together.
///
/// For example, the GPU hits a breakpoint. We interrupt the CPU and return
/// so the same listener can deliver its stop. Until then, Continue fails.
/// After the CPU's interrupt timeout, the next Continue warns and proceeds.
/// A CPU breakpoint also satisfies the request and keeps its own reason.
/// Only a stop caused solely by our interrupt is shown as a target sync.
///
/// A group resume takes one snapshot of the members to start. If a
/// member stops during that work, we finish starting the others before we
/// interrupt them. A second resume cannot start in the meantime.
///
/// This applies to asynchronous user resumes. Synchronous resumes, private
/// state thread operations and expression evaluation remain process-local.
class TargetGroupWithRunControl
    : public llvm::RTTIExtends<TargetGroupWithRunControl, TargetGroup> {
  using Base = llvm::RTTIExtends<TargetGroupWithRunControl, TargetGroup>;

public:
  static char ID;

  /// Acknowledge a pending interrupt or start a group stop. \p interrupted
  /// means LLDB requested an interrupt. A real stop reason still wins.
  static void ProcessDidStop(Process &process, bool interrupted);

  /// Retry a pending interrupt that an auto-continue may have consumed.
  static void ProcessDidRestart(Process &process);

  /// Return the initiating process's result, or std::nullopt for an
  /// independent resume. Warn on peer failures. Refuse overlapping resumes
  /// and resumes while a stop is pending or being published.
  static std::optional<Status> Resume(Process &process);

protected:
  TargetGroupWithRunControl(TargetGroupList &group_list,
                            llvm::StringRef description);

  /// Whether the group's run control is enabled right now.
  virtual bool IsRunControlEnabled() const = 0;

  /// Order live processes so a member never waits on one we start later.
  virtual std::vector<lldb::ProcessSP> GetResumeOrder() const = 0;

private:
  struct PendingStop {
    lldb::ProcessWP process_wp;    // Whose public stop we still need.
    lldb::TargetWP sync_target_wp; // Which target to name on a target sync.
    std::chrono::steady_clock::time_point deadline;
  };

  /// Return the group if enabled. Observing a disabled group discards old
  /// requests so a later breakpoint cannot be mistaken for a reply.
  static std::shared_ptr<TargetGroupWithRunControl>
  GetEnabledGroup(Process &process);

  /// Defer the stop if a resume could still start another peer.
  void StopPeers(Process &initiator);
  /// Record each request before sending it so an immediate reply counts.
  void InterruptPeers(Process &stopped_process,
                      llvm::ArrayRef<lldb::ProcessSP> candidates);

  // At most one request per peer. Caller holds m_run_mutex.
  std::vector<PendingStop>::iterator FindPendingStop(Process &process);
  /// Return true if we were waiting for this peer. Any public stop counts,
  /// even if a breakpoint won the race with our interrupt.
  bool TakePendingStop(Process &process, bool interrupted);
  /// Under m_run_mutex, drop finished or departed peers and separate
  /// timeouts to report from outstanding requests to retry.
  void PrunePendingStops(llvm::ArrayRef<lldb::ProcessSP> members,
                         std::vector<lldb::ProcessSP> &timed_out,
                         std::vector<lldb::ProcessSP> &still_stopping);

  /// Decide under the mutex which processes this request may resume.
  std::optional<Status> ResumeGroup(Process &initiator);
  /// Track successful starts so a failure of the initiating process can
  /// undo just those starts.
  Status ResumeMembers(Process &initiator,
                       llvm::ArrayRef<lldb::ProcessSP> to_resume,
                       std::vector<lldb::ProcessSP> &resumed_peers);
  /// Handle deferred stops and any rollback before admitting another resume.
  void FinishGroupResume(Process &initiator,
                         llvm::ArrayRef<lldb::ProcessSP> peers_to_stop);
  /// Interrupt peers for one batch of stops that arrived during the resume.
  void HandleStopsDuringResume();

  // Never resume, interrupt or label a process while holding this mutex.
  std::mutex m_run_mutex;
  // Block Continue until each requested public stop arrives or times out.
  std::vector<PendingStop> m_pending_stops;
  // Block nested and concurrent resumes until we finish sending interrupts.
  bool m_resuming = false;
  // A GPU can stop before the CPU starts. Interrupting the CPU then would
  // do nothing, so save the GPU's stop until all starts have been issued.
  std::vector<lldb::ProcessWP> m_stops_during_resume;
};

/// A group that accepts a CPU target as its first member, followed by
/// accelerator targets. Its run control is enabled while
/// target.group-synchronize-peers is set on the CPU target.
class TargetGroupCPUAndAccelerators final
    : public llvm::RTTIExtends<TargetGroupCPUAndAccelerators,
                               TargetGroupWithRunControl> {
  using Base = llvm::RTTIExtends<TargetGroupCPUAndAccelerators,
                                 TargetGroupWithRunControl>;

public:
  static char ID;

  /// Return the CPU target, or nullptr if the group has no CPU target.
  lldb::TargetSP GetCPUTarget() const;

private:
  friend class TargetGroupList;

  TargetGroupCPUAndAccelerators(TargetGroupList &group_list,
                                llvm::StringRef description);

  llvm::Error ValidateTargetAddition(const lldb::TargetSP &target_sp,
                                     Role role) const override;

  bool IsRunControlEnabled() const override;

  std::vector<lldb::ProcessSP> GetResumeOrder() const override;
};

} // namespace lldb_private

#endif // LLDB_TARGET_TARGETGROUP_H
