//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains helpers for working with the amd-dbgapi.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_TOOLS_LLDB_SERVER_AMDDBGAPIHELPERS_H
#define LLDB_TOOLS_LLDB_SERVER_AMDDBGAPIHELPERS_H
#include "Plugins/Process/gdb-remote/ProcessGDBRemoteLog.h"
#include "lldb/Utility/AmdDbgApiUtils.h"
#include "lldb/Utility/Log.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Error.h"
#include <amd-dbgapi/amd-dbgapi.h>
#include <cassert>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lldb_private {
namespace lldb_server {

using lldb_private::AmdDbgApiStatusToString;
using lldb_private::RunAmdDbgApiCommand;

#define ENUM_TO_CSTR(e)                                                        \
  case e:                                                                      \
    return #e

inline const char *AmdDbgApiEventKindToString(amd_dbgapi_event_kind_t kind) {
  switch (kind) {
    ENUM_TO_CSTR(AMD_DBGAPI_EVENT_KIND_NONE);
    ENUM_TO_CSTR(AMD_DBGAPI_EVENT_KIND_WAVE_STOP);
    ENUM_TO_CSTR(AMD_DBGAPI_EVENT_KIND_WAVE_COMMAND_TERMINATED);
    ENUM_TO_CSTR(AMD_DBGAPI_EVENT_KIND_CODE_OBJECT_LIST_UPDATED);
    ENUM_TO_CSTR(AMD_DBGAPI_EVENT_KIND_BREAKPOINT_RESUME);
    ENUM_TO_CSTR(AMD_DBGAPI_EVENT_KIND_RUNTIME);
    ENUM_TO_CSTR(AMD_DBGAPI_EVENT_KIND_QUEUE_ERROR);
  }
  assert(false && "unhandled amd_dbgapi_event_kind_t value");
}

inline const char *
AmdDbgApiWaveInfoKindToString(amd_dbgapi_wave_info_t info_kind) {
  switch (info_kind) {
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_STATE);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_STOP_REASON);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_WATCHPOINTS);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_WORKGROUP);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_DISPATCH);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_QUEUE);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_AGENT);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_PROCESS);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_ARCHITECTURE);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_PC);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_EXEC_MASK);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_WORKGROUP_COORD);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_WAVE_NUMBER_IN_WORKGROUP);
    ENUM_TO_CSTR(AMD_DBGAPI_WAVE_INFO_LANE_COUNT);
  }
  assert(false && "unhandled amd_dbgapi_wave_info_t value");
}

inline const char *
AmdDbgApiDispatchInfoKindToString(amd_dbgapi_dispatch_info_t info_kind) {
  switch (info_kind) {
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_QUEUE);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_AGENT);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_PROCESS);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_ARCHITECTURE);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_OS_QUEUE_PACKET_ID);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_BARRIER);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_ACQUIRE_FENCE);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_RELEASE_FENCE);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_GRID_DIMENSIONS);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_WORKGROUP_SIZES);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_GRID_SIZES);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_PRIVATE_SEGMENT_SIZE);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_GROUP_SEGMENT_SIZE);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_KERNEL_ARGUMENT_SEGMENT_ADDRESS);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_KERNEL_DESCRIPTOR_ADDRESS);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_KERNEL_CODE_ENTRY_ADDRESS);
    ENUM_TO_CSTR(AMD_DBGAPI_DISPATCH_INFO_KERNEL_COMPLETION_ADDRESS);
  }
  assert(false && "unhandled amd_dbgapi_dispatch_info_t value");
}

// A halted ROCr loader owns one update until the client finishes its
// breakpoint writes. Only the matching resume event releases the host.
struct PendingLoader {
  lldb::pid_t pid;
  amd_dbgapi_breakpoint_id_t breakpoint;
  amd_dbgapi_client_thread_id_t owner;
  amd_dbgapi_event_id_t update = AMD_DBGAPI_EVENT_NONE;
  bool awaiting_resume = false;

  bool Defer(amd_dbgapi_event_id_t id, amd_dbgapi_event_kind_t kind) {
    if (kind != AMD_DBGAPI_EVENT_KIND_CODE_OBJECT_LIST_UPDATED ||
        update.handle || awaiting_resume)
      return false;
    update = id;
    return true;
  }

  llvm::Error AcknowledgeUpdate(
      llvm::function_ref<llvm::Error(amd_dbgapi_event_id_t)> acknowledge) {
    if (!update.handle)
      return llvm::Error::success();
    // A consumed or invalid handle must never be submitted again.
    if (auto err = acknowledge(std::exchange(update, AMD_DBGAPI_EVENT_NONE)))
      return err;
    awaiting_resume = true;
    return llvm::Error::success();
  }

  bool Matches(amd_dbgapi_breakpoint_id_t bp,
               amd_dbgapi_client_thread_id_t thread) const {
    return awaiting_resume && owner == thread && breakpoint.handle == bp.handle;
  }
};

// Custom deleter for std::unique_ptr that uses FreeDbgApiClientMemory
struct DbgApiClientMemoryDeleter {
  void operator()(void *ptr) const;
};

// Type alias for std::unique_ptr with the custom deleter
//
// Example usage:
// auto ptr =
// DbgApiClientMemoryPtr<SomeType>(static_cast<SomeType*>(raw_ptr_from_dbgapi));
// The memory will be automatically freed when ptr goes out of scope
template <typename T>
using DbgApiClientMemoryPtr = std::unique_ptr<T, DbgApiClientMemoryDeleter>;

// Custom hash function for amd_dbgapi_wave_id_t
struct WaveIdHash {
  std::size_t operator()(const amd_dbgapi_wave_id_t &wave_id) const noexcept {
    return std::hash<uint64_t>{}(wave_id.handle);
  }
};

// Convenient typedef for unordered_set of wave IDs with custom hasher.
using WaveIdSet = std::unordered_set<amd_dbgapi_wave_id_t, WaveIdHash>;

// Convenient typedef for unordered_map of wave IDs with custom hasher.
template <typename T>
using WaveIdMap = std::unordered_map<amd_dbgapi_wave_id_t, T, WaveIdHash>;

} // namespace lldb_server
} // namespace lldb_private

// Comparison operator for amd_dbgapi_wave_id_t to enable sorting
inline bool operator<(const amd_dbgapi_wave_id_t &lhs,
                      const amd_dbgapi_wave_id_t &rhs) {
  return lhs.handle < rhs.handle;
}
inline bool operator==(const amd_dbgapi_wave_id_t &lhs,
                       const amd_dbgapi_wave_id_t &rhs) {
  return lhs.handle == rhs.handle;
}
#endif
