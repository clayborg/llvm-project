//===-- AmdGpuKernelInfo.h --------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_AMDGPU_CORE_AMDGPUKERNELINFO_H
#define LLDB_SOURCE_PLUGINS_PROCESS_AMDGPU_CORE_AMDGPUKERNELINFO_H

#include "lldb/Utility/AmdDbgApiUtils.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"

namespace lldb_private::amdgpu {

inline llvm::StringRef GetQueueTypeName(uint32_t type) {
  switch (type) {
  case AMD_DBGAPI_OS_QUEUE_TYPE_HSA_AQL:
    return "HSA";
  case AMD_DBGAPI_OS_QUEUE_TYPE_AMD_PM4:
    return "PM4";
  case AMD_DBGAPI_OS_QUEUE_TYPE_AMD_SDMA:
    return "SDMA";
  case AMD_DBGAPI_OS_QUEUE_TYPE_AMD_SDMA_XGMI:
    return "SDMA-XGMI";
  default:
    return "unknown";
  }
}

inline llvm::json::Object GetQueueInfo(amd_dbgapi_queue_id_t queue) {
  auto get = [queue](amd_dbgapi_queue_info_t query, auto &value) {
    return amd_dbgapi_queue_get_info(queue, query, sizeof(value), &value) ==
           AMD_DBGAPI_STATUS_SUCCESS;
  };

  llvm::json::Object info{{"id", queue.handle}};
  amd_dbgapi_agent_id_t agent;
  amd_dbgapi_os_queue_id_t os_id;
  amd_dbgapi_global_address_t address;
  amd_dbgapi_size_t size;
  uint32_t type;
  if (get(AMD_DBGAPI_QUEUE_INFO_AGENT, agent))
    info["agent"] = agent.handle;
  if (get(AMD_DBGAPI_QUEUE_INFO_OS_ID, os_id))
    info["qid"] = os_id;
  if (get(AMD_DBGAPI_QUEUE_INFO_ADDRESS, address))
    info["address"] = llvm::formatv("{0:x}", address).str();
  if (get(AMD_DBGAPI_QUEUE_INFO_SIZE, size))
    info["size"] = size;
  if (get(AMD_DBGAPI_QUEUE_INFO_TYPE, type)) {
    info["type"] = GetQueueTypeName(type);
    if (type == AMD_DBGAPI_OS_QUEUE_TYPE_HSA_AQL) {
      // Request just the indices, without copying the packets.
      amd_dbgapi_os_queue_packet_id_t read, write;
      size_t bytes;
      if (amd_dbgapi_queue_packet_list(queue, &read, &write, &bytes, nullptr) ==
          AMD_DBGAPI_STATUS_SUCCESS) {
        info["read"] = read;
        info["write"] = write;
      }
    }
  }
  return info;
}

inline llvm::json::Object GetDispatchInfo(amd_dbgapi_dispatch_id_t dispatch) {
  auto get = [dispatch](amd_dbgapi_dispatch_info_t query, auto &value) {
    return amd_dbgapi_dispatch_get_info(dispatch, query, sizeof(value),
                                        &value) == AMD_DBGAPI_STATUS_SUCCESS;
  };

  // A kernel can be launched more than once at the same entry address.
  llvm::json::Object info{{"id", dispatch.handle}, {"name", "<unknown>"}};
  amd_dbgapi_agent_id_t agent;
  amd_dbgapi_queue_id_t queue;
  amd_dbgapi_os_queue_packet_id_t packet;
  amd_dbgapi_global_address_t address;
  if (get(AMD_DBGAPI_DISPATCH_INFO_AGENT, agent))
    info["agent"] = agent.handle;
  if (get(AMD_DBGAPI_DISPATCH_INFO_QUEUE, queue))
    info["queue"] = queue.handle;
  if (get(AMD_DBGAPI_DISPATCH_INFO_OS_QUEUE_PACKET_ID, packet))
    info["packet"] = packet;
  if (get(AMD_DBGAPI_DISPATCH_INFO_KERNEL_CODE_ENTRY_ADDRESS, address)) {
    info["entry"] = address;
    info["name"] = llvm::formatv("{0:x}", address).str();
  }

  llvm::json::Object args;
  uint32_t grid[3];
  uint16_t group[3];
  if (get(AMD_DBGAPI_DISPATCH_INFO_GRID_SIZES, grid))
    args["grid_size"] = llvm::json::Array{grid[0], grid[1], grid[2]};
  if (get(AMD_DBGAPI_DISPATCH_INFO_WORKGROUP_SIZES, group))
    args["work_group_size"] = llvm::json::Array{group[0], group[1], group[2]};
  amd_dbgapi_size_t size;
  if (get(AMD_DBGAPI_DISPATCH_INFO_GROUP_SEGMENT_SIZE, size))
    args["shared"] = size;
  if (get(AMD_DBGAPI_DISPATCH_INFO_PRIVATE_SEGMENT_SIZE, size))
    args["private"] = size;
  if (get(AMD_DBGAPI_DISPATCH_INFO_KERNEL_DESCRIPTOR_ADDRESS, address))
    args["descriptor"] = llvm::formatv("{0:x}", address).str();
  if (get(AMD_DBGAPI_DISPATCH_INFO_KERNEL_ARGUMENT_SEGMENT_ADDRESS, address))
    args["kernarg"] = llvm::formatv("{0:x}", address).str();
  if (get(AMD_DBGAPI_DISPATCH_INFO_KERNEL_COMPLETION_ADDRESS, address))
    args["completion"] = llvm::formatv("{0:x}", address).str();
  uint32_t value;
  if (get(AMD_DBGAPI_DISPATCH_INFO_BARRIER, value))
    args["barrier"] = value;
  if (get(AMD_DBGAPI_DISPATCH_INFO_ACQUIRE_FENCE, value))
    args["acquire"] = value;
  if (get(AMD_DBGAPI_DISPATCH_INFO_RELEASE_FENCE, value))
    args["release"] = value;
  info["args"] = std::move(args);
  return info;
}

// Match the jGPUGetKernelInfos response in both the live and core plug-ins.
// Return an empty array for a supported query with no active dispatches.
inline llvm::json::Object GetKernelInfos(amd_dbgapi_process_id_t process,
                                         void (*deallocate)(void *)) {
  llvm::json::Object result;
  // Queue enumeration is independent of dispatches so idle queues are visible.
  size_t count = 0;
  amd_dbgapi_queue_id_t *queues = nullptr;
  amd_dbgapi_dispatch_id_t *dispatches = nullptr;
  auto cleanup = llvm::make_scope_exit([&] {
    if (queues)
      deallocate(queues);
    if (dispatches)
      deallocate(dispatches);
  });
  auto by_id = [](auto a, auto b) { return a.handle < b.handle; };
  auto status =
      amd_dbgapi_process_queue_list(process, &count, &queues, nullptr);
  if (status == AMD_DBGAPI_STATUS_SUCCESS) {
    llvm::json::Array entries;
    llvm::MutableArrayRef<amd_dbgapi_queue_id_t> ids(queues, count);
    llvm::sort(ids, by_id);
    for (auto id : ids)
      entries.push_back(GetQueueInfo(id));
    result["amd_queues"] = std::move(entries);
  } else {
    result["queue_error"] = AmdDbgApiStatusToString(status);
    if (status == AMD_DBGAPI_STATUS_FATAL)
      return result;
  }

  status =
      amd_dbgapi_process_dispatch_list(process, &count, &dispatches, nullptr);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    result["dispatch_error"] = AmdDbgApiStatusToString(status);
    return result;
  }
  llvm::json::Array kernels;
  llvm::MutableArrayRef<amd_dbgapi_dispatch_id_t> ids(dispatches, count);
  llvm::sort(ids, by_id);
  for (auto id : ids)
    kernels.push_back(GetDispatchInfo(id));
  result["kernel_infos"] = std::move(kernels);
  static constexpr llvm::StringLiteral summary =
      "kernel ${kernel.info.id}: ${kernel.info.name}"
      "{, agent = ${kernel.info.agent}}{, queue = ${kernel.info.queue}}"
      "{, packet = ${kernel.info.packet}}{, grid = "
      "${kernel.info.args.grid_size}}"
      "{, workgroup = ${kernel.info.args.work_group_size}}";
  result["summary-format"] = summary;
  result["info-format"] =
      (summary + "{\n  descriptor = ${kernel.info.args.descriptor}}"
                 "{, kernarg = ${kernel.info.args.kernarg}}"
                 "{, completion = ${kernel.info.args.completion}}"
                 "{\n  shared = ${kernel.info.args.shared}}"
                 "{, private = ${kernel.info.args.private}}"
                 "{\n  barrier = ${kernel.info.args.barrier}}"
                 "{, acquire = ${kernel.info.args.acquire}}"
                 "{, release = ${kernel.info.args.release}}")
          .str();
  return result;
}
} // namespace lldb_private::amdgpu

#endif // LLDB_SOURCE_PLUGINS_PROCESS_AMDGPU_CORE_AMDGPUKERNELINFO_H
