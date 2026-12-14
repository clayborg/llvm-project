//===-- ThreadGroup.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/ThreadGroup.h"
#include "lldb/Symbol/Function.h"
#include "lldb/Symbol/Symbol.h"
#include "lldb/Symbol/SymbolContext.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/RegisterContext.h"
#include "lldb/Target/StackFrame.h"
#include "lldb/Target/StopInfo.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Target/ThreadList.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FormatVariadic.h"

#include <mutex>

using namespace lldb;
using namespace lldb_private;

std::optional<size_t> ThreadGroup::GetIndexOfThread(lldb::tid_t tid) const {
  if (tid == LLDB_INVALID_THREAD_ID)
    return std::nullopt;
  for (size_t idx = 0; idx < threads.size(); ++idx)
    if (threads[idx] && threads[idx]->GetID() == tid)
      return idx;
  return std::nullopt;
}

StructuredData::ObjectSP ThreadGroup::GetExtendedInfo() const {
  return m_list ? m_list->GetExtendedInfo(*this) : nullptr;
}

StructuredData::ObjectSP ThreadGroup::GetThreadExtendedInfo(size_t idx) const {
  if (!m_list || idx >= threads.size())
    return nullptr;
  return m_list->GetThreadExtendedInfo(*this, idx);
}

ThreadGroupList::~ThreadGroupList() = default;

ThreadGroupSP ThreadGroupList::GetGroupAtIndex(size_t idx) {
  if (idx >= m_groups.size())
    return nullptr;
  // The group lives as long as its list does.
  return ThreadGroupSP(shared_from_this(), &m_groups[idx]);
}

ThreadGroupSP ThreadGroupList::FindGroupOfThread(lldb::tid_t tid) {
  for (size_t idx = 0; idx < m_groups.size(); ++idx)
    if (m_groups[idx].GetIndexOfThread(tid))
      return GetGroupAtIndex(idx);
  return nullptr;
}

ThreadGroup &ThreadGroupList::AppendGroup() {
  ThreadGroup &group = m_groups.emplace_back();
  group.index = m_groups.size() - 1;
  group.m_list = this;
  return group;
}

std::vector<ThreadGroupBy> ThreadGroupList::GetGenericGroupBys() {
  return {
      {thread_group_by::g_stop_reason.str(),
       "Threads that stopped for the same reason."},
      {thread_group_by::g_location.str(),
       "Threads at the same line of a function, or in the same function "
       "where there is no line information."},
      {thread_group_by::g_pc.str(), "Threads at the same program counter."},
      {thread_group_by::g_stack.str(), "Threads with the same call stack."},
  };
}

namespace {

/// Where a thread is, resolved once per distinct program counter.
struct Location {
  Address address;
  std::string function;
  /// Where the function or symbol starts, which tells apart two functions of
  /// one name.
  lldb::addr_t function_start = LLDB_INVALID_ADDRESS;
  LineEntry line_entry;
};

Location ResolveLocation(lldb::addr_t pc, Target &target) {
  Location location;
  if (!location.address.SetLoadAddress(pc, &target))
    return location;
  SymbolContext sc;
  location.address.CalculateSymbolContext(&sc, eSymbolContextFunction |
                                                   eSymbolContextSymbol |
                                                   eSymbolContextLineEntry);
  if (ConstString function = sc.GetFunctionName(Mangled::ePreferDemangled))
    location.function = function.GetString();
  if (sc.function)
    location.function_start = sc.function->GetAddress().GetLoadAddress(&target);
  else if (sc.symbol)
    location.function_start = sc.symbol->GetAddress().GetLoadAddress(&target);
  if (sc.line_entry.IsValid() &&
      sc.line_entry.line != LLDB_INVALID_LINE_NUMBER) {
    location.line_entry = sc.line_entry;
    location.line_entry.ApplyFileMappings(target.shared_from_this());
  }
  return location;
}

/// The key that the threads of one group share, as a string so that one map
/// serves every group-by.
std::string GroupKey(llvm::StringRef group_by, Thread &thread,
                     lldb::StopReason stop_reason, uint64_t stop_value,
                     lldb::addr_t pc, const Location &location) {
  std::string key =
      llvm::formatv("{0}:{1}", (int)stop_reason, stop_value).str();
  if (group_by == thread_group_by::g_stop_reason)
    return key;
  if (group_by == thread_group_by::g_stack) {
    const uint32_t num_frames = thread.GetStackFrameCount();
    for (uint32_t i = 0; i < num_frames; ++i)
      if (StackFrameSP frame_sp = thread.GetStackFrameAtIndex(i))
        key += llvm::formatv("|{0:x}", frame_sp->GetStackID().GetPC()).str();
    return key;
  }
  if (group_by == thread_group_by::g_location) {
    if (location.line_entry.IsValid())
      return llvm::formatv("{0}|{1}|{2}|{3}", key, location.function,
                           location.line_entry.GetFile().GetPath(),
                           location.line_entry.line)
          .str();
    // Without line information the function is the finest location that
    // still means something to a user.
    if (location.function_start != LLDB_INVALID_ADDRESS)
      return llvm::formatv("{0}|function|{1:x}", key, location.function_start)
          .str();
  }
  return llvm::formatv("{0}|{1:x}", key, pc).str();
}

} // namespace

llvm::Expected<ThreadGroupListSP>
ThreadGroupList::Create(Process &process, llvm::StringRef group_by) {
  if (group_by != thread_group_by::g_stop_reason &&
      group_by != thread_group_by::g_location &&
      group_by != thread_group_by::g_pc && group_by != thread_group_by::g_stack)
    return llvm::createStringError(
        llvm::formatv("'{0}' is not a generic thread group-by", group_by));

  auto list_sp = std::make_shared<ThreadGroupList>(
      group_by, process.GetLastNaturalStopID());

  // Copy the threads out under the list's lock and read them outside of it.
  llvm::SmallVector<ThreadSP, 0> threads;
  {
    ThreadList &thread_list = process.GetThreadList();
    std::lock_guard<std::recursive_mutex> guard(thread_list.GetMutex());
    const uint32_t num_threads = thread_list.GetSize();
    threads.reserve(num_threads);
    for (uint32_t i = 0; i < num_threads; ++i)
      threads.push_back(thread_list.GetThreadAtIndex(i));
  }

  Target &target = process.GetTarget();
  const Location unknown_location;
  llvm::DenseMap<lldb::addr_t, Location> locations;
  llvm::StringMap<size_t> group_of_key;
  llvm::SmallVector<llvm::DenseSet<lldb::addr_t>, 0> addresses;

  for (const ThreadSP &thread_sp : threads) {
    if (!thread_sp)
      continue;
    lldb::addr_t pc = LLDB_INVALID_ADDRESS;
    if (RegisterContextSP reg_ctx_sp = thread_sp->GetRegisterContext())
      pc = reg_ctx_sp->GetPC();
    // A thread without stop info did not stop for a reason of its own.
    StopReason stop_reason = eStopReasonNone;
    uint64_t stop_value = 0;
    if (StopInfoSP stop_info_sp = thread_sp->GetStopInfo()) {
      stop_reason = stop_info_sp->GetStopReason();
      stop_value = stop_info_sp->GetValue();
    }

    // DenseMap and DenseSet keep two values of the key type for themselves,
    // LLDB_INVALID_ADDRESS and the one below it, which must not be inserted.
    // A thread at such a PC has no location.
    const bool pc_is_key = pc < LLDB_INVALID_ADDRESS - 1;
    const Location *location = &unknown_location;
    if (pc_is_key) {
      auto location_it = locations.find(pc);
      if (location_it == locations.end())
        location_it =
            locations.try_emplace(pc, ResolveLocation(pc, target)).first;
      location = &location_it->second;
    }

    auto [it, inserted] = group_of_key.try_emplace(
        GroupKey(group_by, *thread_sp, stop_reason, stop_value, pc, *location),
        list_sp->GetSize());
    if (inserted) {
      ThreadGroup &group = list_sp->AppendGroup();
      group.stop_reason = stop_reason;
      group.representative_tid = thread_sp->GetID();
      group.address = location->address;
      group.line_entry = location->line_entry;
      addresses.emplace_back();
    }
    list_sp->m_groups[it->second].threads.push_back(thread_sp);
    if (pc_is_key)
      addresses[it->second].insert(pc);
  }
  for (size_t i = 0; i < addresses.size(); ++i)
    list_sp->m_groups[i].num_locations = addresses[i].size();
  return list_sp;
}
