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

/// Coordinate asynchronous Continue and Step through public process events.
///
/// The group has no thread of its own. The primary listener that removes a
/// stopped event calls ProcessEventData::DoOnRemoval(). If stop actions
/// leave the process stopped, PublishUserStop() calls ProcessDidStop().
/// The same listener may need to deliver the next stop, so blocking here
/// would prevent the group from ever finishing.
///
/// For example, a GPU breakpoint stops a running CPU in two listener calls.
///
/// \verbatim
/// Primary listener                         CPU private state thread
///   Remove GPU stop (group Running)
///     ProcessDidStop(GPU)
///       StopGroup() -> Stopping
///       InterruptSingleProcess() --------> HaltPrivate()
///   Return GPU event
///
///   Remove CPU stop <--------------------- Broadcast CPU stop event
///     ProcessDidStop(CPU)
///       FinishStopIfReady() -> Stopped
///   Return CPU event
/// \endverbatim
///
/// If the CPU stop is missing, Continue and Step check the deadline.
///
/// - Before timeout, LLDB refuses to resume either process.
/// - At timeout, nothing happens. A late stop still counts.
/// - After timeout, LLDB names the late target and refuses a group resume.
///   Wait for the stop or disable synchronization to resume one process.
class TargetGroupWithRunControl
    : public llvm::RTTIExtends<TargetGroupWithRunControl, TargetGroup> {
  using Base = llvm::RTTIExtends<TargetGroupWithRunControl, TargetGroup>;

public:
  static char ID;

  /// Whether the next resume should start all members.
  bool IsRunControlEnabled() const;

  /// Set the server plug-in's preference for target-group.sync-enabled auto.
  void SetDefaultSyncEnabled(bool enabled);

  /// Create the debugger's defaults for groups formed later.
  static lldb::OptionValuePropertiesSP CreateDefaultSettings();

  /// A peer's own breakpoint counts as a stop and keeps its reason, even
  /// when \p interrupted is true. No separate group event is sent.
  static void ProcessDidStop(Process &process, bool interrupted);

  /// Retry an interrupt that a breakpoint condition may have consumed.
  static void ProcessDidRestart(Process &process);

  /// A user interrupt can also start a group stop. Return true if handled.
  static bool HandleInterrupt(Process &process);

  /// Resume \p process and, when synchronized, its peers in dependency order.
  /// A private state thread resumes only \p process.
  ///
  /// All live members must finish publishing their stops before a group
  /// resume. Success means each member accepted its resume request. The
  /// group never waits for public running events.
  ///
  /// Suppose GPU 1 has resumed, GPU 2 is starting, and the CPU is next.
  ///
  /// - **GPU 1 hits a breakpoint.** An immediate interrupt would miss the
  ///   CPU. Finish starting GPU 2 and the CPU, then interrupt both and
  ///   return success.
  /// - **GPU 2 fails or times out.** Leave the CPU stopped, interrupt GPU 1
  ///   if still running, and return GPU 2's error.
  ///
  /// Each process handles its own resume timeout. In both cases, Resume()
  /// returns without waiting for the resulting stop events.
  Status Resume(Process &process);

protected:
  TargetGroupWithRunControl(TargetGroupList &group_list,
                            llvm::StringRef description);

  /// Start dependencies before processes that may wait for them.
  virtual std::vector<lldb::ProcessSP> GetResumeOrder() const = 0;

private:
  friend class TargetGroupList;
  class TargetGroupOptionValueProperties;

  /// Install callbacks once the group has a shared owner.
  void InitializeSettings(Debugger &debugger);
  void SettingsChanged();

  enum class State { Stopped, Resuming, Running, Stopping };

  struct GroupStop {
    lldb::TargetWP initiating_target;
    // Until the last interrupt goes out, even an immediate reply must
    // leave the group in Stopping.
    std::optional<std::chrono::steady_clock::time_point> deadline =
        std::nullopt;
  };

  /// Only a synchronized run owns process events, even if the user has
  /// changed the setting for the next resume.
  bool IsActive() const;
  static std::shared_ptr<TargetGroupWithRunControl>
  GetActiveGroup(Process &process);

  /// Check the previous stop and reserve the group for a synchronized run.
  Status TryBeginResume(llvm::ArrayRef<lldb::ProcessSP> members,
                        bool synchronize);

  /// Record the first request. If a GPU stops before the CPU starts,
  /// defer the interrupts until the resume loop finishes.
  void RequestStop(std::unique_lock<std::mutex> &lock, Process &process,
                   llvm::ArrayRef<lldb::ProcessSP> members);

  /// Send interrupts after the resume loop and set the deadline after the
  /// last send. A zero target-group.stop-timeout uses the longest interrupt
  /// timeout among outstanding peers.
  void StopGroup(std::unique_lock<std::mutex> &lock,
                 llvm::ArrayRef<lldb::ProcessSP> members);

  /// Called with m_run_mutex held. The process publishing its stop has
  /// already committed to stopping, but cannot resume until labeling ends.
  void FinishStopIfReady(llvm::ArrayRef<lldb::ProcessSP> members,
                         Process *publishing = nullptr);

  // Never call a process plug-in or change a stop reason under this lock.
  mutable std::mutex m_run_mutex;

  /// All members share one settings collection. Callbacks copy changes
  /// under m_run_mutex so event handlers never read a setting during a write.
  lldb::OptionValuePropertiesSP m_settings_sp;
  /// An explicit user setting overrides the server plug-in's default.
  /// In auto mode the override is unset.
  std::optional<bool> m_sync_enabled;
  bool m_default_sync_enabled = false;
  std::chrono::seconds m_stop_timeout{0};

  /// Tracks the group's execution phase. While resuming, defer interrupts
  /// until the resume loop finishes so they reach newly started peers.
  State m_state = State::Stopped;

  /// Identifies the target that requested a stop and the deadline for peers.
  /// This can hold an early stop during Resuming. It never tracks resumes.
  std::optional<GroupStop> m_stop;
};

/// A group that accepts a CPU target as its first member, followed by
/// accelerator targets.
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
