//===-- SBThreadGroupList.h -------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_API_SBTHREADGROUPLIST_H
#define LLDB_API_SBTHREADGROUPLIST_H

#include "lldb/API/SBDefines.h"

namespace lldb {

/// The groups one group-by produces for the threads of a process at one stop.
/// See SBProcess::GetThreadGroups.
class LLDB_API SBThreadGroupList {
public:
  SBThreadGroupList();

  SBThreadGroupList(const lldb::SBThreadGroupList &rhs);

  const lldb::SBThreadGroupList &operator=(const lldb::SBThreadGroupList &rhs);

  ~SBThreadGroupList();

  explicit operator bool() const;

  bool IsValid() const;

  /// The name of the group-by that produced the groups.
  const char *GetGroupBy() const;

  /// The stop of the process that the groups describe. Compare it with
  /// SBProcess::GetStopID() to tell whether the list is still current.
  uint32_t GetStopID() const;

  size_t GetSize() const;

  lldb::SBThreadGroup GetGroupAtIndex(size_t idx) const;

  /// Find the group that holds a thread.
  ///
  /// The search takes time in proportion to the number of threads in the
  /// list. To visit every thread, iterate over the groups instead.
  ///
  /// \param[in] tid
  ///     The thread's ID, as SBThread::GetThreadID returns it.
  ///
  /// \return
  ///     The group, which is invalid when no group holds the thread.
  lldb::SBThreadGroup FindGroupOfThread(lldb::tid_t tid) const;

private:
  friend class SBProcess;

  SBThreadGroupList(const lldb::ThreadGroupListSP &list_sp);

  lldb::ThreadGroupListSP m_opaque_sp;
};

} // namespace lldb

#endif // LLDB_API_SBTHREADGROUPLIST_H
