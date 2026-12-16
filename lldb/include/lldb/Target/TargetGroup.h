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
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ExtensibleRTTI.h"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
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

/// Coordinate stops and asynchronous resumes across a group of processes.
///
/// When a process stops for the user, the thread handling the event
/// interrupts the other running processes (its peers) and returns. Each peer
/// stops on its own, and a peer that stopped only for the interrupt reports
/// a target sync stop. Until each peer has stopped, or reached its own
/// target.process.interrupt-timeout, Process::Resume() fails for every
/// process of the group. LLDB warns about a peer that times out and leaves it
/// running. If a breakpoint's auto-continue restarts a peer that the group
/// waits for, the group interrupts it again.
///
/// Process::Resume() requests a resume for each eligible stopped process.
/// It returns without waiting for running events. Process::ResumeSynchronous()
/// still resumes and waits for just one process.
///
/// While a group resume runs, any other resume of a process in the group
/// fails, even one that a callback makes on the resume's own thread. A
/// group resume resumes only the processes that are stopped as it starts. A
/// stop delivered on another thread during the resume waits for the resume to
/// end, then stops the group.
///
/// The group leaves expression evaluation to the process running it.
/// Calls from a private state thread affect only that process. Stops that
/// LLDB handles there, such as a plug-in's own breakpoint in the CPU, do not
/// reach the user: the plug-in synchronizes those itself.
class TargetGroupWithRunControl
    : public llvm::RTTIExtends<TargetGroupWithRunControl, TargetGroup> {
  using Base = llvm::RTTIExtends<TargetGroupWithRunControl, TargetGroup>;

public:
  static char ID;

  /// Called when a stop of \p process is for the user and will not restart,
  /// while \p process publishes the stop (see Process::IsPublishingStop()).
  /// \p interrupted tells whether an interrupt caused the stop. Interrupt the
  /// running peers of \p process without waiting for them. Ignore the
  /// initial stop on launch, attach or connect, the stop of a peer that a
  /// group stop interrupted, and stops that another operation handles
  /// through its own listener.
  static void ProcessDidStop(Process &process, bool interrupted);

  /// Called when a stop of \p process restarted it, for example after a
  /// breakpoint condition that is false or a stop hook that continues. If a
  /// group stop waits for \p process, interrupt it again.
  static void ProcessDidRestart(Process &process);

  /// Called by Process::Resume() before it takes the public run lock.
  ///
  /// \return
  ///     std::nullopt tells the caller to resume \p process on its own.
  ///     Otherwise, return the group's result to the caller. A failure to
  ///     resume a peer emits a warning. A failure to resume \p process
  ///     returns an error, as does a group stop or resume in progress.
  static std::optional<Status> Resume(Process &process);

protected:
  TargetGroupWithRunControl(TargetGroupList &group_list,
                            llvm::StringRef description);

  /// Whether the group's run control is enabled right now.
  virtual bool IsRunControlEnabled() const = 0;

  /// Return the group's live processes in the order in which a group resume
  /// resumes them. If process A can wait for process B to resume, put B
  /// before A. For example, TargetGroupCPUAndAccelerators returns the
  /// accelerators, then the CPU.
  virtual std::vector<lldb::ProcessSP> GetResumeOrder() const = 0;

private:
  /// The group of \p process, if its run control is enabled right now.
  static std::shared_ptr<TargetGroupWithRunControl>
  GetEnabledGroup(Process &process);

  /// Whether the calling thread is the private state thread of a process of
  /// the group.
  bool IsOnPrivateStateThread() const;

  /// Stop the group for \p initiator, once no group resume runs on another
  /// thread. A stop during a group resume on this thread is left to that
  /// resume.
  void StopPeers(Process &initiator);
  /// Interrupt the running peers of \p initiator and put them in
  /// m_pending_stops.
  void InterruptPeers(Process &initiator);
  /// If a group stop waits for \p process, forget it, label the stop as a
  /// target sync if \p interrupted, and return true.
  bool TakePendingStop(Process &process, bool interrupted);
  /// Forget the pending peers that stopped or exited. Move the ones that
  /// timed out to \p timed_out, and add the others to \p still_stopping. The
  /// caller holds m_run_mutex.
  void UpdatePendingStops(std::vector<lldb::ProcessSP> &timed_out,
                          std::vector<lldb::ProcessSP> &still_stopping);
  /// Resume the group for \p initiator. See Resume().
  std::optional<Status> ResumeGroup(Process &initiator);
  /// End the group resume and wake the threads that wait for it.
  void EndResume();

  /// Notified when a group resume ends. A stop delivered on another thread
  /// waits on it before it stops the group.
  std::condition_variable m_run_cv;
  /// Protects the members below. Under it, only read process state that
  /// cannot call back into the group. Release it before resuming,
  /// interrupting or labeling a process.
  std::mutex m_run_mutex;
  /// Whether a group resume is in progress, and the thread that runs it.
  bool m_resume_in_progress = false;
  std::thread::id m_resume_thread;
  /// Process::Resume() calls back into the group. Allow that call once for
  /// this process, then clear it before any callbacks can run.
  lldb::ProcessWP m_resuming_process_wp;
  /// A peer that a group stop interrupted and whose stop has not arrived yet.
  struct PendingStop {
    lldb::ProcessWP process_wp;
    /// The target whose stop interrupted the peer.
    lldb::TargetWP sync_target_wp;
    /// When the group gives up on the peer.
    std::chrono::steady_clock::time_point deadline;
  };
  std::vector<PendingStop> m_pending_stops;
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
