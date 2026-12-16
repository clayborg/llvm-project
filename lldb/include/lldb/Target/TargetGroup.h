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

/// Coordinate stops and asynchronous resumes across a group of processes,
/// such as a CPU process and its GPU processes.
///
/// Group stops. When a process stops for the user, ProcessDidStop()
/// interrupts the other running processes of the group (its peers) and
/// returns without waiting for them. The group records each interrupted peer
/// as a pending stop until the peer's stop arrives. A peer that stopped only
/// because of the interrupt reports a target sync stop, which names the
/// target that stopped first.
///
/// Group resumes. Process::Resume() of any process resumes every stopped
/// process of the group, in GetResumeOrder(), and returns without waiting for
/// running events. Until every pending peer has stopped, a resume is
/// refused, so that the user cannot resume part of the group by accident. A
/// peer that doesn't stop within its target.process.interrupt-timeout no
/// longer holds up a resume: the next resume warns about it and leaves it
/// running. Process::ResumeSynchronous() still resumes and waits for just one
/// process.
///
/// Stops and resumes arrive on different threads, so they can overlap:
/// - a resume refuses to start while a process tells the group about its
///   stop (see Process::IsPublishingStop()).
/// - while a group resume runs, any other resume of a process in the group
///   fails, even one that a callback makes on the resume's own thread.
/// - a process can still stop during a group resume. The group stops its
///   peers once the resume has started every process. See
///   HandleStopsDuringResume().
/// - if the resume fails, it interrupts the peers that it started.
/// - if a breakpoint's auto-continue restarts a peer that the group waits
///   for, the group interrupts it again.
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
  /// while \p process publishes the stop (see Process::PublishUserStop()).
  /// \p interrupted tells whether an interrupt caused the stop.
  ///
  /// If the group waits for \p process, the stop answers the group's
  /// interrupt (see TakePendingStop()). Otherwise, stop the group: interrupt
  /// the running peers of \p process without waiting for them. Ignore the
  /// initial stop on launch, attach or connect, and stops that another
  /// operation, such as an expression, handles through its own listener.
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
  /// A peer that a group stop interrupted and whose stop has not arrived yet.
  struct PendingStop {
    lldb::ProcessWP process_wp;
    /// The target whose stop interrupted the peer.
    lldb::TargetWP sync_target_wp;
    /// When the group gives up on the peer.
    std::chrono::steady_clock::time_point deadline;
  };

  /// The group of \p process, if its run control is enabled right now.
  static std::shared_ptr<TargetGroupWithRunControl>
  GetEnabledGroup(Process &process);

  // Group stops.

  /// Stop the group for \p initiator, which stopped for the user. This only
  /// decides when: during a group resume, the stop waits in
  /// m_stops_during_resume (see HandleStopsDuringResume()). Otherwise, call
  /// InterruptPeers() right away.
  void StopPeers(Process &initiator);
  /// Interrupt the running processes of \p candidates, other than \p
  /// stopped_process, and record them in m_pending_stops, so that a resume
  /// waits for them. Their stops show \p stopped_process as the reason of the
  /// target sync. Besides StopPeers(), the end of a group resume calls this:
  /// for the stops during the resume, and to stop again only the peers that
  /// a failed resume started.
  void InterruptPeers(Process &stopped_process,
                      llvm::ArrayRef<lldb::ProcessSP> candidates);

  // Pending stops. A pending stop is a peer that the group interrupted and
  // still waits for. For example, the CPU stops at a breakpoint and the group
  // interrupts the GPU. Until the GPU's stop arrives, a resume is refused.
  // When it arrives, it is labeled as a target sync with the CPU. The caller
  // holds m_run_mutex, except for TakePendingStop().

  /// The pending stop of \p process, or m_pending_stops.end(). The group
  /// records at most one per process. For example, when the CPU and the
  /// first GPU stop at once, the GPU's group stop leaves alone a second GPU
  /// that the CPU's group stop already interrupted.
  std::vector<PendingStop>::iterator FindPendingStop(Process &process);
  /// Called when the stop of \p process arrives. Return true if the group
  /// waits for \p process: the stop then answers the group stop instead of
  /// starting another one. Forget the pending stop, and label the stop as a
  /// target sync if \p interrupted. For example, the GPU's interrupted stop
  /// after the CPU's breakpoint is a target sync. If the GPU hit a breakpoint
  /// of its own before the interrupt arrived, it keeps the breakpoint as its
  /// reason, and still doesn't stop the group a second time.
  bool TakePendingStop(Process &process, bool interrupted);
  /// Called when a resume starts, to find out whether the group still waits
  /// for a peer. Forget the pending stops that no longer hold up the resume:
  /// the peer stopped or exited, or reached its interrupt timeout, which
  /// also adds it to \p timed_out for a warning. Add the peers that the group
  /// still waits for to \p still_stopping, so that the refused resume
  /// interrupts them again, in case one missed its interrupt.
  void PrunePendingStops(std::vector<lldb::ProcessSP> &timed_out,
                         std::vector<lldb::ProcessSP> &still_stopping);

  // Group resumes.

  /// Resume the group for \p initiator. See Resume().
  std::optional<Status> ResumeGroup(Process &initiator);
  /// Whether a group resume is in progress. The caller holds m_run_mutex.
  bool IsResuming() const { return m_resume_thread != std::thread::id(); }
  /// Return true, once, if this thread runs the group resume and is resuming
  /// \p process through Process::Resume(). For example, the group resumes
  /// the GPU with Process::Resume(), which calls back into Resume(): this
  /// lets that call resume the GPU on its own, instead of refusing it as a
  /// second group resume. Any other call, such as a callback's, is refused.
  /// The caller holds m_run_mutex.
  bool ConsumeResumePermission(Process &process);
  /// Resume \p to_resume in order, skipping the peers that are no longer
  /// stopped or that evaluate an expression. Add the peers that resumed to
  /// \p resumed_peers.
  ///
  /// \return
  ///     The error if \p initiator fails to resume.
  Status ResumeMembers(Process &initiator,
                       llvm::ArrayRef<lldb::ProcessSP> to_resume,
                       std::vector<lldb::ProcessSP> &resumed_peers);
  /// Called once the group resume has started every process that it can.
  /// Stop the group for the stops during the resume, interrupt \p
  /// peers_to_stop, and end the resume. Until then, the resume stays in
  /// progress, so another resume cannot start before the group stops.
  void FinishGroupResume(Process &initiator,
                         llvm::ArrayRef<lldb::ProcessSP> peers_to_stop);
  /// Stop the group for each process that stopped during the group resume.
  /// A group resume refuses other resumes, but a process can still stop. For
  /// example, the group resumes the GPU first, and the GPU hits a breakpoint
  /// while the group still resumes the CPU. Interrupting the peers right away
  /// would find the CPU still stopped and leave it alone, and the resume
  /// would then start it, leaving the GPU stopped alone. Once the resume has
  /// started every process, the interrupt reaches the CPU.
  void HandleStopsDuringResume();

  /// Protects the members below. Under it, only read process state that
  /// cannot call back into the group. Release it before resuming,
  /// interrupting or labeling a process.
  std::mutex m_run_mutex;
  /// The thread that runs a group resume, if one is in progress.
  std::thread::id m_resume_thread;
  /// The process that the group resume is resuming through
  /// Process::Resume(). See ConsumeResumePermission().
  lldb::ProcessWP m_resuming_process_wp;
  /// The peers that the group interrupted and still waits for. A resume is
  /// refused while one is here.
  std::vector<PendingStop> m_pending_stops;
  /// The processes that stopped for the user during a group resume. See
  /// HandleStopsDuringResume().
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
