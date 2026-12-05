//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the implementation of the decoding algorithms of
// DeviceState.h. The purpose is to improve readability when inspecting
// this functionality by keeping these functions together.
//
//===----------------------------------------------------------------------===//

#include "DeviceState.h"

#include "../Utils/Utils.h"
#include "Plugins/Process/gdb-remote/ProcessGDBRemoteLog.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/Endian.h"

using namespace lldb_private;
using namespace lldb_private::lldb_server;
using namespace lldb_private::process_gdb_remote;

/// Calculate a linearized thread index for a thread given its thread index
/// and the block dimension.
static uint64_t CalculateFlatThreadIdx(const CuDim3 &base_thread_idx,
                                       const CuDim3 &block_dim) {
  return base_thread_idx.x + base_thread_idx.y * block_dim.x +
         base_thread_idx.z * block_dim.x * block_dim.y;
}

/// Calculate the thread index for a thread given its linearized thread index
/// and the block dimension.
static ThreadIdx CalculateThreadIdx(uint64_t flat_thread_idx,
                                    const CuDim3 &block_dim) {
  ThreadIdx thread_idx{};
  if (block_dim.x == 0 || block_dim.y == 0 || block_dim.z == 0)
    return thread_idx;

  uint64_t current_id = flat_thread_idx;
  thread_idx.x = current_id % block_dim.x;
  current_id /= block_dim.x;

  thread_idx.y = current_id % block_dim.y;
  current_id /= block_dim.y;

  thread_idx.z = current_id % block_dim.z;

  return thread_idx;
}

size_t ThreadState::DecodeThreadInfoBuffer(
    uint8_t *buffer, const CUDBGDeviceInfo &device_info,
    const CUDBGDeviceInfoSizes &device_info_sizes,
    bool thread_attributes_present, const ExceptionInfo *warp_exception,
    const ThreadIdx &thread_idx, bool at_breakpoint, bool is_active) {
  Log *log = GetLog(GDBRLog::Plugin);

  size_t buffer_offset = 0;
  const CUDBGLaneInfo &thread_info =
      *reinterpret_cast<const CUDBGLaneInfo *>(buffer);
  buffer_offset += device_info_sizes.laneInfoSize;

  if (thread_attributes_present) {
    uint32_t thread_attribute_flags = *(uint32_t *)(buffer + buffer_offset);
    buffer_offset += sizeof(uint32_t);

    for (uint32_t flags = thread_attribute_flags; flags;
         flags = flags & (flags - 1)) {
      int flag = __builtin_ctz(flags);
      switch (flag) {
      default:
        LLDB_LOGV(log, "Unknown thread/lane attribute flag: {}", flag);
      }
      buffer_offset += device_info_sizes.laneInfoAttributeSizes[flag];
    }
  }

  m_pc = thread_info.virtualPC;
  m_thread_idx = thread_idx;
  m_thread_nvgpu.GetRegisterContext().InvalidateAllRegisters();
  SetIsActive(is_active);

  // Is this thread is active, then we know exactly its stop reason, otherwise
  // we just set it to stopped without a particular reason.
  if (is_active) {
    m_exception = warp_exception;
    if (m_exception)
      m_thread_nvgpu.SetStoppedByException(*m_exception);
    else if (at_breakpoint)
      m_thread_nvgpu.SetStoppedByBreakpoint();
    else
      m_thread_nvgpu.SetStopped();
  } else {
    m_exception = {};
    m_thread_nvgpu.SetStopped();
  }

  return buffer_offset;
}

llvm::Expected<size_t> WarpState::DecodeWarpInfoBuffer(
    uint8_t *buffer, const CUDBGDeviceInfo &device_info,
    const CUDBGDeviceInfoSizes &device_info_sizes,
    std::function<llvm::Expected<const CUDBGGridInfo &>(uint64_t)>
        get_grid_info,
    bool at_breakpoint) {
  Log *log = GetLog(GDBRLog::Plugin);
  llvm::StringRef log_indent = "    ";

  size_t buffer_offset = 0;
  const CUDBGWarpInfo &warp_info =
      *reinterpret_cast<const CUDBGWarpInfo *>(buffer);
  buffer_offset += device_info_sizes.warpInfoSize;

  StaticBitset<uint32_t> thread_update_mask(
      std::numeric_limits<uint32_t>::max());
  bool thread_attributes_present = false;

  m_uniform_registers.reset();
  m_uniform_predicate_registers.reset();
  m_current_num_regular_registers = std::nullopt;
  m_exception = std::nullopt;
  m_hit_breakpoint_handle.reset();
  std::optional<uint64_t> errorPC;
  std::optional<nvgpu::Dim3u> cluster_idx;
  std::optional<nvgpu::Dim3u> cluster_dim;

  CUDBGException_t exception = CUDBG_EXCEPTION_NONE;

  for (uint32_t flags = warp_info.warpAttributeFlags; flags;
       flags = flags & (flags - 1)) {
    int flag = __builtin_ctz(flags);
    switch (flag) {
    case CUDBG_WARP_ATTRIBUTE_LANE_ATTRIBUTES: {
      thread_attributes_present = true;
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_EXCEPTION: {
      exception = static_cast<CUDBGException_t>(
          *reinterpret_cast<const uint32_t *>(buffer + buffer_offset));
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_HIT_BREAKPOINT_HANDLE: {
      uint32_t size = device_info_sizes.warpInfoAttributeSizes[flag];
      if (size < sizeof(CUDBGBreakpointHandle))
        return createStringErrorFmt("Invalid breakpoint handle size {0}", size);
      DataExtractor data(buffer + buffer_offset, size,
                         endian::InlHostByteOrder(), sizeof(uint64_t));
      lldb::offset_t offset = 0;
      m_hit_breakpoint_handle = data.GetU64(&offset);
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_ERRORPC: {
      errorPC = *reinterpret_cast<const uint64_t *>(buffer + buffer_offset);
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_CLUSTERIDX: {
      cluster_idx = nvgpu::ToDim3u(
          *reinterpret_cast<const CuDim3 *>(buffer + buffer_offset));
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_CLUSTERDIM: {
      cluster_dim = nvgpu::ToDim3u(
          *reinterpret_cast<const CuDim3 *>(buffer + buffer_offset));
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_LANE_UPDATE_MASK: {
      thread_update_mask.Update(
          *reinterpret_cast<const uint32_t *>(buffer + buffer_offset));
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_CLUSTER_EXCEPTION_TARGET_BLOCK_IDX: {
      // TODO: store the warp cluster exception target block index.
      break;
    }
    default: {
      LLDB_LOGV(log, "{}Unknown warp attribute flag: {}", log_indent, flag);
    }
    }

    buffer_offset += device_info_sizes.warpInfoAttributeSizes[flag];
  }

  if (errorPC.has_value() && exception == CUDBG_EXCEPTION_NONE)
    return createStringErrorFmt(
        "Warp {0} of SM {1} has error PC {2:x} but no exception",
        *m_physical_coords.warp, *m_physical_coords.sm, *errorPC);

  if (exception != CUDBG_EXCEPTION_NONE)
    m_exception = ExceptionInfo(exception, errorPC);

  llvm::Expected<const CUDBGGridInfo &> grid_info =
      get_grid_info(warp_info.gridId);
  if (!grid_info)
    return grid_info.takeError();
  m_logical_coords.context_id = grid_info->context;
  m_logical_coords.grid_id = warp_info.gridId;
  // The driver omits both cluster attributes for a warp outside a cluster,
  // whose grid has zero cluster dimensions.
  m_logical_coords.cluster = nvgpu::ClusterInfo{
      cluster_idx.value_or(nvgpu::Dim3u{0, 0, 0}),
      cluster_dim.value_or(nvgpu::ToDim3u(grid_info->clusterDim))};
  m_logical_coords.block_idx = nvgpu::ToDim3u(warp_info.blockIdx);
  m_logical_coords.thread_idx.reset();

  uint64_t flat_thread_idx =
      CalculateFlatThreadIdx(warp_info.baseThreadIdx, grid_info->blockDim);

  LLDB_LOGV(log, "{}Updated threads mask: {:x}", log_indent,
            thread_update_mask.GetStorage());
  if (thread_update_mask.AreAllBitsSet())
    LLDB_LOGV(log, "{}All threads will be updated", log_indent);

  StaticBitset<uint32_t> valid_threads(warp_info.validLanes);
  StaticBitset<uint32_t> active_threads(warp_info.activeLanes);

  for (uint32_t thread_id = 0; thread_id < m_threads.size(); ++thread_id) {
    bool is_valid = valid_threads[thread_id];
    m_threads[thread_id].SetIsValid(is_valid);
    bool is_active = active_threads[thread_id];
    if (is_valid)
      m_threads[thread_id].SetIsActive(is_active);

    bool is_updated = thread_update_mask[thread_id];
    if (is_updated) {
      // This is fully valid thread with up-to-date information.
      if (is_valid) {
        buffer_offset += m_threads[thread_id].DecodeThreadInfoBuffer(
            buffer + buffer_offset, device_info, device_info_sizes,
            thread_attributes_present,
            m_exception ? &m_exception.value() : nullptr,
            CalculateThreadIdx(flat_thread_idx + thread_id,
                               grid_info->blockDim),
            at_breakpoint, is_active);
      }
      // An invalid thread in this case means that the thread has exited.
      // We don't do anything because it won't be reported.
    }
  }

  return buffer_offset;
}

llvm::Expected<size_t> SMState::DecodeSMInfoBuffer(
    uint8_t *buffer, const CUDBGDeviceInfo &device_info,
    const CUDBGDeviceInfoSizes &device_info_sizes,
    std::function<llvm::Expected<const CUDBGGridInfo &>(uint64_t)>
        get_grid_info) {
  Log *log = GetLog(GDBRLog::Plugin);
  llvm::StringRef log_indent = "  ";

  size_t buffer_offset = 0;
  const CUDBGSMInfo &sm_info = *reinterpret_cast<const CUDBGSMInfo *>(buffer);
  buffer_offset += device_info_sizes.smInfoSize;

  StaticBitset<uint64_t> updated_warps_mask(
      std::numeric_limits<uint64_t>::max());

  for (uint32_t flags = sm_info.smAttributeFlags; flags;
       flags = flags & (flags - 1)) {
    int flag = __builtin_ctz(flags);
    switch (flag) {
    case CUDBG_SM_ATTRIBUTE_WARP_UPDATE_MASK: {
      updated_warps_mask.Update(
          *reinterpret_cast<const uint64_t *>(buffer + buffer_offset));
      break;
    }
    default:
      LLDB_LOGV(log, "{}Unknown SM attribute flag: {}", log_indent, flag);
    }

    buffer_offset += device_info_sizes.smInfoAttributeSizes[flag];
  }

  LLDB_LOGV(log, "{}Updated warps mask: {:x}", log_indent,
            updated_warps_mask.GetStorage());

  StaticBitset<uint64_t> valid_warps(sm_info.warpValidMask);
  StaticBitset<uint64_t> warps_at_breakpoint(sm_info.warpBrokenMask);

  for (uint32_t warp_id = 0; warp_id < m_warps.size(); ++warp_id) {
    bool is_valid = valid_warps[warp_id];
    m_warps[warp_id].SetIsValid(is_valid);
    if (!is_valid)
      continue;

    bool is_updated = updated_warps_mask[warp_id];

    LLDB_LOGV(log, "{}Warp {} is updated: {}", log_indent, warp_id, is_updated);
    if (!is_updated)
      continue;
    llvm::Expected<size_t> consumed = m_warps[warp_id].DecodeWarpInfoBuffer(
        buffer + buffer_offset, device_info, device_info_sizes, get_grid_info,
        warps_at_breakpoint[warp_id]);
    if (!consumed)
      return consumed.takeError();
    buffer_offset += *consumed;
  }

  return buffer_offset;
}

llvm::Error DeviceState::DecodeDeviceInfoBuffer(uint8_t *buffer, size_t size) {
  Log *log = GetLog(GDBRLog::Plugin);

  size_t buffer_offset = 0;
  const CUDBGDeviceInfo &device_info =
      *reinterpret_cast<const CUDBGDeviceInfo *>(buffer);
  buffer_offset += m_device_info_sizes.deviceInfoSize;

  std::optional<DynamicBitset> sm_update_mask;

  for (uint32_t flags = device_info.deviceAttributeFlags; flags;
       flags = flags & (flags - 1)) {
    int flag = __builtin_ctz(flags);
    size_t attribute_bytes_size =
        m_device_info_sizes.deviceInfoAttributeSizes[flag];
    llvm::StringRef bytes(
        reinterpret_cast<const char *>(buffer + buffer_offset),
        attribute_bytes_size);

    switch (flag) {
    case CUDBG_DEVICE_ATTRIBUTE_SM_ACTIVE_MASK: {
      m_sm_active_mask = DynamicBitset(bytes, m_num_sms);
      LLDB_LOGV(log, "SM active mask: 0x{}", m_sm_active_mask.AsHex());
      break;
    }
    case CUDBG_DEVICE_ATTRIBUTE_SM_EXCEPTION_MASK: {
      m_sm_exception_mask = DynamicBitset(bytes, m_num_sms);
      LLDB_LOGV(log, "SM exception mask: 0x{}", m_sm_exception_mask.AsHex());
      break;
    }
    case CUDBG_DEVICE_ATTRIBUTE_SM_UPDATE_MASK: {
      LLDB_LOGV(log, "SM update mask: {}", bytes);
      sm_update_mask = DynamicBitset(bytes, m_num_sms);
      break;
    }
    default:
      LLDB_LOGV(log, "Unknown device attribute flag: {}", flag);
    }

    buffer_offset += attribute_bytes_size;
  }

  for (uint32_t sm_index = 0; sm_index < m_num_sms; ++sm_index) {
    // An SM the response does not update keeps its state, active or not. The
    // driver leaves such an SM out of the active mask too, so taking the mask
    // as is would drop every unchanged SM's threads.
    bool is_updated =
        sm_update_mask.has_value() ? sm_update_mask->Get(sm_index) : true;
    if (!is_updated)
      continue;

    bool is_active = m_sm_active_mask[sm_index];
    m_sms[sm_index].SetIsActive(is_active);
    LLDB_LOGV(log, "SM {} is updated, active: {}", sm_index, is_active);
    if (!is_active)
      continue;
    llvm::Expected<size_t> consumed = m_sms[sm_index].DecodeSMInfoBuffer(
        buffer + buffer_offset, device_info, m_device_info_sizes,
        [this](uint64_t grid_id) -> llvm::Expected<const CUDBGGridInfo &> {
          return this->GetGridInfo(grid_id);
        });
    if (!consumed)
      return consumed.takeError();
    buffer_offset += *consumed;
  }

  if (buffer_offset != size)
    return createStringErrorFmt("The CUDA debugger API reported {0} bytes of "
                                "device info, but decoding read {1}",
                                size, buffer_offset);
  return llvm::Error::success();
}

llvm::Error DeviceState::BatchUpdate() {
  // An update reports only what changed since the previous read. The API
  // promises the whole state when it cannot report changes, but a first read
  // must not depend on that: after a late attach, the device has run kernels
  // that nothing has read.
  CUDBGDeviceInfoQueryType_t query_type =
      m_state_read ? CUDBG_RESPONSE_TYPE_UPDATE : CUDBG_RESPONSE_TYPE_FULL;
  uint32_t data_length = 0;
  CUDBGResult res = m_api->getDeviceInfo(
      m_device_id, query_type, m_device_info_buffer.data(),
      m_device_info_sizes.requiredBufferSize, &data_length);
  if (res != CUDBG_SUCCESS)
    return createStringErrorFmt(
        "Failed to read the state of CUDA device {0}. {1}", m_device_id,
        cudbgGetErrorString(res));

  if (llvm::Error err =
          DecodeDeviceInfoBuffer(m_device_info_buffer.data(), data_length))
    return createStringErrorFmt(
        "Failed to decode the state of CUDA device {0}. {1}", m_device_id,
        llvm::toString(std::move(err)));
  m_state_read = true;
  return llvm::Error::success();
}
