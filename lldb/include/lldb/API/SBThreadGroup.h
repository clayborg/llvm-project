//===-- SBThreadGroup.h -----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_API_SBTHREADGROUP_H
#define LLDB_API_SBTHREADGROUP_H

#include "lldb/API/SBDefines.h"

namespace lldb {

/// One group of the threads of a process at a stop: threads that share a
/// stop reason, a location, or whatever the group-by of its list keys on.
///
/// What the group says about itself (its size, stop reason and location)
/// describes the stop its list was built for. Its threads are the process's
/// threads, so what is read from one of them is that thread's state now.
class LLDB_API SBThreadGroup {
public:
  SBThreadGroup();

  SBThreadGroup(const lldb::SBThreadGroup &rhs);

  const lldb::SBThreadGroup &operator=(const lldb::SBThreadGroup &rhs);

  ~SBThreadGroup();

  explicit operator bool() const;

  bool IsValid() const;

  /// The group's index in its list, or UINT32_MAX for an invalid group.
  uint32_t GetIndex() const;

  /// What the group is called, when only the platform of the process can
  /// say: a platform names the groups of a group-by it added.
  ///
  /// \return
  ///     The name, or null for a group-by that every process offers.
  const char *GetName() const;

  /// Whether every thread of the group stopped for the same reason. Only
  /// then does GetStopReason return it.
  bool HasStopReason() const;

  /// The stop reason that the threads of the group share.
  ///
  /// \return
  ///     The stop reason, which is eStopReasonNone for threads that did not
  ///     stop for a reason of their own, or eStopReasonInvalid when
  ///     HasStopReason is false.
  lldb::StopReason GetStopReason() const;

  /// The ID of a thread whose own state, such as its stop description,
  /// describes the group.
  lldb::tid_t GetRepresentativeThreadID() const;

  /// Where the group is: the address of its representative thread, which
  /// gives the module, function and symbol.
  lldb::SBAddress GetAddress() const;

  /// The file and line of GetAddress, with the target's source map applied
  /// as a stack frame applies it. GetAddress().GetLineEntry() does not apply
  /// the source map.
  lldb::SBLineEntry GetLineEntry() const;

  /// The number of distinct program counters among the threads.
  size_t GetNumLocations() const;

  size_t GetNumThreads() const;

  /// The threads of the group, in the order of the process's thread list.
  ///
  /// A group holds on to its threads as an SBThreadCollection does: keeping
  /// a list after the process resumed keeps the threads of that stop alive.
  lldb::SBThread GetThreadAtIndex(size_t idx) const;

  /// Find a thread in the group.
  ///
  /// The search takes time in proportion to the number of threads in the
  /// group. To visit every thread, use GetThreadAtIndex instead.
  ///
  /// \param[in] tid
  ///     The thread's ID, as SBThread::GetThreadID returns it.
  ///
  /// \return
  ///     The thread's index in the group, or UINT32_MAX when the thread is
  ///     not in the group.
  uint32_t GetIndexOfThread(lldb::tid_t tid) const;

  /// What only the platform of the process knows about the group.
  ///
  /// \return
  ///     A dictionary that the platform defines, which is invalid when the
  ///     platform has nothing to add.
  lldb::SBStructuredData GetExtendedInfo() const;

  /// What only the platform of the process knows about a thread of the
  /// group.
  ///
  /// \param[in] idx
  ///     The thread's index in the group.
  ///
  /// \return
  ///     A dictionary that the platform defines, which is invalid when the
  ///     platform has nothing to add.
  lldb::SBStructuredData GetThreadExtendedInfoAtIndex(size_t idx) const;

private:
  friend class SBThreadGroupList;

  SBThreadGroup(const lldb::ThreadGroupSP &group_sp);

  lldb::ThreadGroupSP m_opaque_sp;
};

} // namespace lldb

#endif // LLDB_API_SBTHREADGROUP_H
