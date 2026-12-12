//===-- ThreadGroup.h -------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TARGET_THREADGROUP_H
#define LLDB_TARGET_THREADGROUP_H

#include "lldb/Core/Address.h"
#include "lldb/Symbol/LineEntry.h"
#include "lldb/Utility/StructuredData.h"
#include "lldb/lldb-defines.h"
#include "lldb/lldb-enumerations.h"
#include "lldb/lldb-forward.h"
#include "lldb/lldb-types.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lldb_private {

/// A named rule that gives each thread of a stopped process the key it is
/// grouped by. Every process offers the generic ones below, and a platform
/// can add its own (see Platform::GetThreadGroupBys).
struct ThreadGroupBy {
  std::string name;
  /// One line a user interface can show next to the name.
  std::string description;
};

/// The group-bys every process offers. Each of them keys on the stop reason
/// and its value (breakpoint site, signal, exception code) too, so a thread
/// that hit a breakpoint is not grouped with threads that merely are at the
/// same place.
namespace thread_group_by {
/// Same stop reason and stop value.
inline constexpr llvm::StringLiteral g_stop_reason = "stop-reason";
/// Same function and line. Without line information, the same function;
/// without a function, the same program counter.
inline constexpr llvm::StringLiteral g_location = "location";
/// Same program counter.
inline constexpr llvm::StringLiteral g_pc = "pc";
/// Same call stack: the same program counter in every frame, as
/// `thread backtrace unique` compares stacks. This is the one generic
/// group-by that unwinds every thread.
inline constexpr llvm::StringLiteral g_stack = "stack";
} // namespace thread_group_by

/// One group of the threads of a process at a stop. A group belongs to the
/// ThreadGroupList that built it and is reached through it.
struct ThreadGroup {
  /// The group's index in its list.
  size_t index = 0;
  /// What the group is called, when only its provider can say: a platform
  /// names the groups of a group-by it added. Empty for the generic
  /// group-bys, whose groups a consumer describes from the facts below.
  std::string name;
  /// The stop reason every thread of the group shares, or nullopt when the
  /// threads stopped for different reasons, which a group-by that does not
  /// key on the stop reason allows.
  std::optional<lldb::StopReason> stop_reason;
  /// A thread whose own state, such as its stop description, describes the
  /// group.
  lldb::tid_t representative_tid = LLDB_INVALID_THREAD_ID;
  /// Where the group is: the representative thread's program counter.
  Address address;
  /// The line entry of \a address, with the target's source map applied as
  /// a stack frame applies it.
  LineEntry line_entry;
  /// The number of distinct program counters among the threads.
  size_t num_locations = 0;
  /// The threads, in the order of the process's thread list. The group
  /// shares ownership of them, as a ThreadCollection does, so a list that
  /// outlives its stop keeps the threads of that stop alive.
  std::vector<lldb::ThreadSP> threads;

  /// The index of thread \a tid in \a threads, or nullopt when it is not in
  /// the group.
  std::optional<size_t> GetIndexOfThread(lldb::tid_t tid) const;

  /// What only the platform knows about the group, as a dictionary the
  /// platform defines, or nullptr when there is nothing to add.
  StructuredData::ObjectSP GetExtendedInfo() const;

  /// The same for the thread at \a idx.
  StructuredData::ObjectSP GetThreadExtendedInfo(size_t idx) const;

private:
  friend class ThreadGroupList;
  const ThreadGroupList *m_list = nullptr;
};

/// The groups one group-by produces for the threads of a process at one
/// stop.
///
/// A platform that knows more about its threads than lldb does builds a
/// subclass, and answers the extended-info queries from what it kept while
/// grouping.
class ThreadGroupList : public std::enable_shared_from_this<ThreadGroupList> {
public:
  ThreadGroupList(llvm::StringRef group_by, uint32_t stop_id)
      : m_group_by(group_by.str()), m_stop_id(stop_id) {}
  virtual ~ThreadGroupList();

  /// The group-bys every process offers, the default first.
  static std::vector<ThreadGroupBy> GetGenericGroupBys();

  /// Group the threads of a stopped process by one of the generic group-bys.
  /// Each thread's program counter and stop info are read once, and each
  /// distinct address is resolved once. Grouping by stack also unwinds each
  /// thread.
  ///
  /// \param[in] process
  ///     The stopped process.
  ///
  /// \param[in] group_by
  ///     The name of a generic group-by.
  ///
  /// \return
  ///     The groups, in the order their first thread appears in the thread
  ///     list, or an error when \a group_by is not a generic group-by.
  static llvm::Expected<lldb::ThreadGroupListSP>
  Create(Process &process, llvm::StringRef group_by);

  llvm::StringRef GetGroupBy() const { return m_group_by; }

  /// The natural stop of the process that the groups describe (see
  /// Process::GetLastNaturalStopID).
  uint32_t GetStopID() const { return m_stop_id; }

  size_t GetSize() const { return m_groups.size(); }

  /// The group at \a idx, sharing ownership with this list, or nullptr past
  /// the end.
  lldb::ThreadGroupSP GetGroupAtIndex(size_t idx);

  /// The group that holds thread \a tid, or nullptr when none does.
  lldb::ThreadGroupSP FindGroupOfThread(lldb::tid_t tid);

  /// Append an empty group and return it for the caller to fill. The
  /// reference is valid until the next call.
  ThreadGroup &AppendGroup();

  llvm::ArrayRef<ThreadGroup> GetGroups() const { return m_groups; }

  /// What only the platform knows about \a group, which belongs to this
  /// list.
  virtual StructuredData::ObjectSP
  GetExtendedInfo(const ThreadGroup &group) const {
    return nullptr;
  }

  /// The same for the thread at \a idx of \a group.
  virtual StructuredData::ObjectSP
  GetThreadExtendedInfo(const ThreadGroup &group, size_t idx) const {
    return nullptr;
  }

private:
  std::string m_group_by;
  uint32_t m_stop_id;
  std::vector<ThreadGroup> m_groups;
};

} // namespace lldb_private

#endif // LLDB_TARGET_THREADGROUP_H
