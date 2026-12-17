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

/// Coordinate asynchronous stops and resumes across the group's processes.
///
/// A resume succeeds when every member accepts its request. A GPU can hit
/// a breakpoint before the CPU even starts, so we don't require all members
/// to be running at once or wait for public running events.
///
/// The first public stop interrupts the other members. Before the next
/// resume, every live member must finish publishing its stop, whatever the
/// reason. Only stops need a group deadline because a peer's stop event
/// can still be queued after the peer has stopped.
///
/// Return to the listener after sending interrupts so it can deliver those
/// events. Synchronous resumes and internal operations stay process-local.
class TargetGroupWithRunControl
    : public llvm::RTTIExtends<TargetGroupWithRunControl, TargetGroup> {
  using Base = llvm::RTTIExtends<TargetGroupWithRunControl, TargetGroup>;

public:
  static char ID;

  bool IsRunControlEnabled() const;

  /// Change the policy at a complete stop. After an interrupt timeout the
  /// user can also disable synchronization to control members independently.
  Status SetRunControlEnabled(bool enabled);

  /// Report a final public stop. An interrupt request can race a breakpoint,
  /// so \p interrupted alone cannot tell us why the process stopped.
  static void ProcessDidStop(Process &process, bool interrupted);

  /// Retry an interrupt that a breakpoint condition may have consumed.
  static void ProcessDidRestart(Process &process);

  /// Return true if the group handled the asynchronous interrupt.
  static bool HandleInterrupt(Process &process);

  /// Return std::nullopt if the caller should resume this process alone.
  static std::optional<Status> Resume(Process &process);

protected:
  TargetGroupWithRunControl(TargetGroupList &group_list,
                            llvm::StringRef description);

  /// Start dependencies before processes that may wait for them.
  virtual std::vector<lldb::ProcessSP> GetResumeOrder() const = 0;

private:
  enum class State { Stopped, Resuming, Running, Stopping };

  struct GroupStop {
    lldb::TargetWP initiating_target;
    // Until the last interrupt goes out, even an immediate reply must
    // leave the group in Stopping.
    std::optional<std::chrono::steady_clock::time_point> deadline =
        std::nullopt;
  };

  /// Reserve the group before starting the first process.
  Status TryBeginResume(llvm::ArrayRef<lldb::ProcessSP> members);

  /// Record the first request. If a GPU stops before the CPU starts,
  /// defer the interrupts until the resume loop finishes.
  void RequestStop(std::unique_lock<std::mutex> &lock, Process &process,
                   llvm::ArrayRef<lldb::ProcessSP> members);

  /// Send the interrupts once all starts have been issued.
  void StopGroup(std::unique_lock<std::mutex> &lock,
                 llvm::ArrayRef<lldb::ProcessSP> members);

  /// Called with m_run_mutex held. The process publishing its stop has
  /// already committed to stopping, but cannot resume until labeling ends.
  void FinishStopIfReady(llvm::ArrayRef<lldb::ProcessSP> members,
                         Process *publishing = nullptr);

  // Never call a process plug-in or change a stop reason under this lock.
  mutable std::mutex m_run_mutex;

  /// Controls whether we enable group synchronization so the group's processes
  /// stop and resume together.
  bool m_enabled = false;

  /// Tracks the group's execution phase. While resuming, defer interrupts
  /// until the resume loop finishes so they reach newly started peers.
  State m_state = State::Stopped;

  /// Records the initiating target and deadline for a pending group stop.
  /// Keep the request after a timeout so a late reply still counts.
  std::optional<GroupStop> m_stop;
};

/// A CPU followed by its accelerators. Resume the accelerators first.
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

  std::vector<lldb::ProcessSP> GetResumeOrder() const override;
};

} // namespace lldb_private

#endif // LLDB_TARGET_TARGETGROUP_H
