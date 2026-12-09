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

#include <initializer_list>
#include <type_traits>

using namespace lldb_private;
using namespace lldb_private::lldb_server;
using namespace lldb_private::process_gdb_remote;

/// Calculate a linearized thread index for a thread given its thread index
/// and the block dimension.
static uint64_t CalculateFlatThreadIdx(const nvgpu::Dim3u &base_thread_idx,
                                       const nvgpu::Dim3u &block_dim) {
  return base_thread_idx.x + base_thread_idx.y * block_dim.x +
         base_thread_idx.z * block_dim.x * block_dim.y;
}

namespace {
/// One field of a record in the device information buffer.
struct RecordField {
  /// Where the header puts the field in its record.
  size_t offset;
  /// The size of the type the decoder reads for the field.
  size_t size;
  /// Whether the header declares the field with that type.
  bool type_matches;
};
} // namespace

/// Describe \a field of \a Record, which the decoder reads as a \a Type.
#define RECORD_FIELD(Record, field, Type)                                      \
  (RecordField{offsetof(Record, field), sizeof(Type),                          \
               std::is_same_v<decltype(Record::field), Type>})

/// Return true if a record of \a record_size bytes consists of \a fields, in
/// that order, with nothing between them or after them.
static constexpr bool
RecordHasFields(size_t record_size, std::initializer_list<RecordField> fields) {
  size_t end = 0;
  for (const RecordField &field : fields) {
    if (!field.type_matches || field.offset != end)
      return false;
    end += field.size;
  }
  return end == record_size;
}

/// Read a CuDim3 from the device information buffer as a Dim3u.
static nvgpu::Dim3u GetDim3(const DataExtractor &data,
                            lldb::offset_t *offset_ptr) {
  nvgpu::Dim3u dim;
  dim.x = data.GetU32(offset_ptr);
  dim.y = data.GetU32(offset_ptr);
  dim.z = data.GetU32(offset_ptr);
  return dim;
}

/// Calculate the thread index for a thread given its linearized thread index
/// and the block dimension.
static ThreadIdx CalculateThreadIdx(uint64_t flat_thread_idx,
                                    const nvgpu::Dim3u &block_dim) {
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
    const DataExtractor &data, lldb::offset_t offset,
    const CUDBGDeviceInfoSizes &device_info_sizes,
    bool thread_attributes_present, const ExceptionInfo *warp_exception,
    bool at_breakpoint, bool is_active) {
  Log *log = GetLog(GDBRLog::Plugin);

  const lldb::offset_t start = offset;
  // CUDBGLaneInfo's only field. A header sync that changes the record's
  // layout fails this assert rather than misdecoding the buffer.
  static_assert(
      RecordHasFields(sizeof(CUDBGLaneInfo),
                      {RECORD_FIELD(CUDBGLaneInfo, virtualPC, uint64_t)}),
      "the read below follows CUDBGLaneInfo's layout");
  lldb::offset_t field_offset = offset;
  uint64_t virtual_pc = data.GetU64(&field_offset);
  offset += device_info_sizes.laneInfoSize;

  if (thread_attributes_present) {
    // Move past the flags word even when the buffer ends before it, so that
    // DecodeDeviceInfoBuffer's size check rejects such a response.
    lldb::offset_t flags_offset = offset;
    uint32_t thread_attribute_flags = data.GetU32(&flags_offset);
    offset += sizeof(uint32_t);

    for (uint32_t flags = thread_attribute_flags; flags;
         flags = flags & (flags - 1)) {
      int flag = __builtin_ctz(flags);
      switch (flag) {
      default:
        LLDB_LOGV(log, "Unknown thread/lane attribute flag: {}", flag);
      }
      offset += device_info_sizes.laneInfoAttributeSizes[flag];
    }
  }

  m_pc = virtual_pc;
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

  return offset - start;
}

llvm::Expected<size_t> WarpState::DecodeWarpInfoBuffer(
    const DataExtractor &data, lldb::offset_t offset,
    const CUDBGDeviceInfoSizes &device_info_sizes, bool at_breakpoint) {
  Log *log = GetLog(GDBRLog::Plugin);
  llvm::StringRef log_indent = "    ";

  const lldb::offset_t start = offset;
  // CUDBGWarpInfo's fields, in order. A header sync that changes the
  // record's layout fails this assert rather than misdecoding the buffer.
  static_assert(
      RecordHasFields(
          sizeof(CUDBGWarpInfo),
          {RECORD_FIELD(CUDBGWarpInfo, gridId, uint64_t),
           RECORD_FIELD(CUDBGWarpInfo, blockIdx, CuDim3),
           RECORD_FIELD(CUDBGWarpInfo, baseThreadIdx, CuDim3),
           RECORD_FIELD(CUDBGWarpInfo, validLanes, uint32_t),
           RECORD_FIELD(CUDBGWarpInfo, activeLanes, uint32_t),
           RECORD_FIELD(CUDBGWarpInfo, warpAttributeFlags, uint32_t)}),
      "the reads below follow CUDBGWarpInfo's layout");
  lldb::offset_t field_offset = offset;
  uint64_t grid_id = data.GetU64(&field_offset);
  nvgpu::Dim3u block_idx = GetDim3(data, &field_offset);
  nvgpu::Dim3u base_thread_idx = GetDim3(data, &field_offset);
  uint32_t valid_lanes = data.GetU32(&field_offset);
  uint32_t active_lanes = data.GetU32(&field_offset);
  uint32_t warp_attribute_flags = data.GetU32(&field_offset);
  offset += device_info_sizes.warpInfoSize;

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

  for (uint32_t flags = warp_attribute_flags; flags;
       flags = flags & (flags - 1)) {
    int flag = __builtin_ctz(flags);
    // Reading an attribute's value moves only this copy of the offset. The
    // attribute's size from the API moves the offset itself.
    lldb::offset_t attribute_offset = offset;
    switch (flag) {
    case CUDBG_WARP_ATTRIBUTE_LANE_ATTRIBUTES: {
      thread_attributes_present = true;
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_EXCEPTION: {
      exception = static_cast<CUDBGException_t>(data.GetU32(&attribute_offset));
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_HIT_BREAKPOINT_HANDLE: {
      uint32_t size = device_info_sizes.warpInfoAttributeSizes[flag];
      if (size < sizeof(CUDBGBreakpointHandle))
        return createStringErrorFmt("Invalid breakpoint handle size {0}", size);
      m_hit_breakpoint_handle = data.GetU64(&attribute_offset);
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_ERRORPC: {
      errorPC = data.GetU64(&attribute_offset);
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_CLUSTERIDX: {
      cluster_idx = GetDim3(data, &attribute_offset);
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_CLUSTERDIM: {
      cluster_dim = GetDim3(data, &attribute_offset);
      break;
    }
    case CUDBG_WARP_ATTRIBUTE_LANE_UPDATE_MASK: {
      thread_update_mask.Update(data.GetU32(&attribute_offset));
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

    offset += device_info_sizes.warpInfoAttributeSizes[flag];
  }

  if (errorPC.has_value() && exception == CUDBG_EXCEPTION_NONE)
    return createStringErrorFmt(
        "Warp {0} of SM {1} has error PC {2:x} but no exception",
        *m_physical_coords.warp, *m_physical_coords.sm, *errorPC);

  if (exception != CUDBG_EXCEPTION_NONE)
    m_exception = ExceptionInfo(exception, errorPC);

  m_logical_coords.grid_id = grid_id;
  m_logical_coords.block_idx = block_idx;
  m_logical_coords.thread_idx.reset();
  m_base_thread_idx = base_thread_idx;
  m_reported_cluster_idx = cluster_idx;
  m_reported_cluster_dim = cluster_dim;

  LLDB_LOGV(log, "{}Updated threads mask: {:x}", log_indent,
            thread_update_mask.GetStorage());
  if (thread_update_mask.AreAllBitsSet())
    LLDB_LOGV(log, "{}All threads will be updated", log_indent);

  StaticBitset<uint32_t> valid_threads(valid_lanes);
  StaticBitset<uint32_t> active_threads(active_lanes);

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
        offset += m_threads[thread_id].DecodeThreadInfoBuffer(
            data, offset, device_info_sizes, thread_attributes_present,
            m_exception ? &m_exception.value() : nullptr, at_breakpoint,
            is_active);
      }
      // An invalid thread in this case means that the thread has exited.
      // We don't do anything because it won't be reported.
    }
  }

  return offset - start;
}

void WarpState::ForgetLaunch() {
  m_logical_coords = {};
  m_base_thread_idx.reset();
  m_reported_cluster_idx.reset();
  m_reported_cluster_dim.reset();
  for (ThreadState &thread : m_threads)
    thread.SetThreadIdx(std::nullopt);
}

void WarpState::ApplyGridInfo(const CUDBGGridInfo &grid_info) {
  m_logical_coords.context_id = grid_info.context;
  // The driver omits both cluster attributes for a warp outside a cluster,
  // whose grid has zero cluster dimensions.
  m_logical_coords.cluster = nvgpu::ClusterInfo{
      m_reported_cluster_idx.value_or(nvgpu::Dim3u{0, 0, 0}),
      m_reported_cluster_dim.value_or(nvgpu::ToDim3u(grid_info.clusterDim))};

  if (!m_base_thread_idx)
    return;
  const nvgpu::Dim3u block_dim = nvgpu::ToDim3u(grid_info.blockDim);
  const uint64_t flat_thread_idx =
      CalculateFlatThreadIdx(*m_base_thread_idx, block_dim);
  for (uint32_t lane = 0; lane < m_threads.size(); ++lane)
    if (m_threads[lane].IsValid())
      m_threads[lane].SetThreadIdx(
          CalculateThreadIdx(flat_thread_idx + lane, block_dim));
}

llvm::Expected<size_t>
SMState::DecodeSMInfoBuffer(const DataExtractor &data, lldb::offset_t offset,
                            const CUDBGDeviceInfoSizes &device_info_sizes) {
  Log *log = GetLog(GDBRLog::Plugin);
  llvm::StringRef log_indent = "  ";

  const lldb::offset_t start = offset;
  // CUDBGSMInfo's fields, in order. A header sync that changes the record's
  // layout fails this assert rather than misdecoding the buffer.
  static_assert(
      RecordHasFields(sizeof(CUDBGSMInfo),
                      {RECORD_FIELD(CUDBGSMInfo, warpValidMask, uint64_t),
                       RECORD_FIELD(CUDBGSMInfo, warpBrokenMask, uint64_t),
                       RECORD_FIELD(CUDBGSMInfo, smAttributeFlags, uint32_t)}),
      "the reads below follow CUDBGSMInfo's layout");
  lldb::offset_t field_offset = offset;
  uint64_t warp_valid_mask = data.GetU64(&field_offset);
  uint64_t warp_broken_mask = data.GetU64(&field_offset);
  uint32_t sm_attribute_flags = data.GetU32(&field_offset);
  offset += device_info_sizes.smInfoSize;

  StaticBitset<uint64_t> updated_warps_mask(
      std::numeric_limits<uint64_t>::max());

  for (uint32_t flags = sm_attribute_flags; flags;
       flags = flags & (flags - 1)) {
    int flag = __builtin_ctz(flags);
    switch (flag) {
    case CUDBG_SM_ATTRIBUTE_WARP_UPDATE_MASK: {
      lldb::offset_t attribute_offset = offset;
      updated_warps_mask.Update(data.GetU64(&attribute_offset));
      break;
    }
    default:
      LLDB_LOGV(log, "{}Unknown SM attribute flag: {}", log_indent, flag);
    }

    offset += device_info_sizes.smInfoAttributeSizes[flag];
  }

  LLDB_LOGV(log, "{}Updated warps mask: {:x}", log_indent,
            updated_warps_mask.GetStorage());

  StaticBitset<uint64_t> valid_warps(warp_valid_mask);
  StaticBitset<uint64_t> warps_at_breakpoint(warp_broken_mask);

  for (uint32_t warp_id = 0; warp_id < m_warps.size(); ++warp_id) {
    bool is_valid = valid_warps[warp_id];
    // A warp that stops being valid has finished the launch it ran.
    if (m_warps[warp_id].IsValid() && !is_valid)
      m_warps[warp_id].ForgetLaunch();
    m_warps[warp_id].SetIsValid(is_valid);
    if (!is_valid)
      continue;

    bool is_updated = updated_warps_mask[warp_id];

    LLDB_LOGV(log, "{}Warp {} is updated: {}", log_indent, warp_id, is_updated);
    if (!is_updated)
      continue;
    llvm::Expected<size_t> consumed = m_warps[warp_id].DecodeWarpInfoBuffer(
        data, offset, device_info_sizes, warps_at_breakpoint[warp_id]);
    if (!consumed)
      return consumed.takeError();
    offset += *consumed;
  }

  return offset - start;
}

llvm::Error DeviceState::DecodeDeviceInfoBuffer(uint8_t *buffer, size_t size) {
  Log *log = GetLog(GDBRLog::Plugin);

  // The buffer packs its records and their attributes without padding, so a
  // field can be at any address. Reading one through a typed pointer is
  // undefined behavior when the address is misaligned, so every read goes
  // through a DataExtractor.
  DataExtractor data(buffer, size, endian::InlHostByteOrder(), sizeof(void *));

  lldb::offset_t field_offset = offsetof(CUDBGDeviceInfo, deviceAttributeFlags);
  uint32_t device_attribute_flags = data.GetU32(&field_offset);
  lldb::offset_t offset = m_device_info_sizes.deviceInfoSize;

  std::optional<DynamicBitset> sm_update_mask;

  for (uint32_t flags = device_attribute_flags; flags;
       flags = flags & (flags - 1)) {
    int flag = __builtin_ctz(flags);
    size_t attribute_bytes_size =
        m_device_info_sizes.deviceInfoAttributeSizes[flag];
    const uint8_t *attribute_bytes =
        data.PeekData(offset, attribute_bytes_size);
    if (!attribute_bytes)
      return createStringErrorFmt(
          "Device attribute {0} ends past the {1} bytes of device info", flag,
          size);
    llvm::StringRef bytes(reinterpret_cast<const char *>(attribute_bytes),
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

    offset += attribute_bytes_size;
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
    llvm::Expected<size_t> consumed =
        m_sms[sm_index].DecodeSMInfoBuffer(data, offset, m_device_info_sizes);
    if (!consumed)
      return consumed.takeError();
    offset += *consumed;
  }

  if (offset != size)
    return createStringErrorFmt("The CUDA debugger API reported {0} bytes of "
                                "device info, but decoding read {1}",
                                size, offset);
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
  if (llvm::Error err = RefreshResidentGrids())
    return createStringErrorFmt(
        "Failed to decode the state of CUDA device {0}. {1}", m_device_id,
        llvm::toString(std::move(err)));
  return llvm::Error::success();
}
