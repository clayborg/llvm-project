//===-- LLDBServerPluginAMDGPU.cpp -----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LLDBServerPluginAMDGPU.h"
#include "AmdDbgApiHelpers.h"
#include "Plugins/Process/gdb-remote/GDBRemoteCommunicationServerLLGS.h"
#include "Plugins/Process/gdb-remote/ProcessGDBRemoteLog.h"
#include "ProcessAMDGPU.h"
#include "lldb/Host/common/NativeRegisterContext.h"
#include "lldb/Host/common/NativeThreadProtocol.h"
#include "lldb/Host/common/TCPSocket.h"
#include "lldb/Host/posix/ConnectionFileDescriptorPosix.h"
#include "lldb/Utility/GPUGDBRemotePackets.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/Status.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Threading.h"

#include "Plugins/Utils/Utils.h"
#include <amd-dbgapi/amd-dbgapi.h>
#include <cinttypes>
#include <cstdint>
#include <optional>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <utility>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::lldb_server;
using namespace lldb_private::process_gdb_remote;

static amd_dbgapi_status_t amd_dbgapi_client_process_get_info_callback(
    amd_dbgapi_client_process_id_t client_process_id,
    amd_dbgapi_client_process_info_t query, size_t value_size, void *value) {
  LLDBServerPluginAMDGPU *debugger =
      reinterpret_cast<LLDBServerPluginAMDGPU *>(client_process_id);
  lldb::pid_t pid = debugger->GetNativeProcess()->GetID();
  LLDB_LOGF(GetLog(GDBRLog::Plugin),
            "amd_dbgapi_client_process_get_info_callback callback, with query "
            "%d, pid %lu",
            query, (unsigned long)pid);
  switch (query) {
  case AMD_DBGAPI_CLIENT_PROCESS_INFO_OS_PID: {
    if (value_size != sizeof(amd_dbgapi_os_process_id_t))
      return AMD_DBGAPI_STATUS_ERROR_INVALID_ARGUMENT_COMPATIBILITY;
    *static_cast<amd_dbgapi_os_process_id_t *>(value) = pid;
    return AMD_DBGAPI_STATUS_SUCCESS;
  }
  case AMD_DBGAPI_CLIENT_PROCESS_INFO_CORE_STATE: {
    return AMD_DBGAPI_STATUS_SUCCESS;
  }
  }
  return AMD_DBGAPI_STATUS_SUCCESS;
}

// Internal name used to identify the gpu loader breakpoint.
// We match this name in the GPUBreakpointInfo passed into the
// `BreakpointWasHit` callback to identify which breakpoint was hit.
static constexpr uint32_t kGpuLoaderBreakpointIdentifier = 1;

// Set the internal gpu breakpoint by symbol name instead of using the address
// passed into the `insert_breakpoint` callback. The ROCdbgapi library
// uses the `amd_dbgapi_insert_breakpoint_callback` to communicate the address
// where the breakpoint should be set to catch all changes to the loaded code
// objects (e.g. when a new kernel is loaded). The callback is triggered during
// the processing of the call to the `amd_dbgapi_process_next_pending_event`
// that handles the AMD_DBGAPI_EVENT_KIND_RUNTIME event type when the runtime
// is first loaded. Instead of trying to set the breakpoint on demand at a
// time when the cpu is running, it is easier to set the breakpoint when we
// create the connection to a known symbol name. Otherwise, we have to halt the
// cpu process which shows a public stop to the user. See PR for more discussion
// on the issues and alternatives:
// https://github.com/clayborg/llvm-project/pull/20
static const char *kSetDbgApiBreakpointByName =
    "_ZN4rocr19_loader_debug_stateEv"; // rocr::_loader_debug_state

static amd_dbgapi_status_t amd_dbgapi_insert_breakpoint_callback(
    amd_dbgapi_client_process_id_t client_process_id,
    amd_dbgapi_global_address_t address,
    amd_dbgapi_breakpoint_id_t breakpoint_id) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "insert_breakpoint callback at address: 0x%" PRIx64, address);

  LLDBServerPluginAMDGPU *debugger =
      reinterpret_cast<LLDBServerPluginAMDGPU *>(client_process_id);
  LLDBServerPluginAMDGPU::GPUInternalBreakpointInfo bp_info;
  bp_info.addr = address;
  bp_info.breakpoint_id = breakpoint_id;
  debugger->m_gpu_internal_bp.emplace(std::move(bp_info));

  if (kSetDbgApiBreakpointByName) {
    LLDB_LOGF(log,
              "ignoring breakpoint address 0x%" PRIx64
              " and using name '%s' instead",
              address, kSetDbgApiBreakpointByName);
  } else {
    debugger->GetNativeProcess()->Halt();
    debugger->m_wait_for_gpu_internal_bp_stop = true;
  }
  return AMD_DBGAPI_STATUS_SUCCESS;
}

/* remove_breakpoint callback.  */

static amd_dbgapi_status_t amd_dbgapi_remove_breakpoint_callback(
    amd_dbgapi_client_process_id_t client_process_id,
    amd_dbgapi_breakpoint_id_t breakpoint_id) {
  LLDB_LOGF(GetLog(GDBRLog::Plugin), "remove_breakpoint callback for %" PRIu64,
            breakpoint_id.handle);
  return AMD_DBGAPI_STATUS_SUCCESS;
}

// Reads or writes host process memory for dbgapi. Returning success without
// transferring any bytes would make dbgapi report the unchanged buffer as the
// memory's contents.
static amd_dbgapi_status_t amd_dbgapi_xfer_global_memory_callback(
    amd_dbgapi_client_process_id_t client_process_id,
    amd_dbgapi_global_address_t global_address, amd_dbgapi_size_t *value_size,
    void *read_buffer, const void *write_buffer) {
  Log *log = GetLog(GDBRLog::Plugin);
  if (!value_size || (read_buffer == nullptr) == (write_buffer == nullptr))
    return AMD_DBGAPI_STATUS_ERROR_INVALID_ARGUMENT_COMPATIBILITY;

  LLDBServerPluginAMDGPU *debugger =
      reinterpret_cast<LLDBServerPluginAMDGPU *>(client_process_id);
  NativeProcessProtocol *process = debugger->GetNativeProcess();
  if (!process)
    return AMD_DBGAPI_STATUS_ERROR_PROCESS_EXITED;

  size_t bytes_transferred = 0;
  Status error = read_buffer
                     ? process->ReadMemory(global_address, read_buffer,
                                           *value_size, bytes_transferred)
                     : process->WriteMemory(global_address, write_buffer,
                                            *value_size, bytes_transferred);
  LLDB_LOGF(log,
            "xfer_global_memory callback: %s 0x%" PRIx64 ", %" PRIu64
            " of %" PRIu64 " bytes%s%s",
            read_buffer ? "read" : "write", global_address,
            (uint64_t)bytes_transferred, (uint64_t)*value_size,
            error.Fail() ? ": " : "", error.AsCString(""));
  if (bytes_transferred == 0 && *value_size > 0) {
    *value_size = 0;
    return AMD_DBGAPI_STATUS_ERROR_MEMORY_ACCESS;
  }
  *value_size = bytes_transferred;
  return AMD_DBGAPI_STATUS_SUCCESS;
}

static void amd_dbgapi_log_message_callback(amd_dbgapi_log_level_t level,
                                            const char *message) {
  LLDB_LOGF(GetLog(GDBRLog::Plugin), "ROCdbgapi [%d]: %s", level, message);
}

static amd_dbgapi_callbacks_t s_dbgapi_callbacks = {
    malloc,
    free,
    amd_dbgapi_client_process_get_info_callback,
    amd_dbgapi_insert_breakpoint_callback,
    amd_dbgapi_remove_breakpoint_callback,
    amd_dbgapi_xfer_global_memory_callback,
    amd_dbgapi_log_message_callback,
};

LLDBServerPluginAMDGPU::LLDBServerPluginAMDGPU(
    LLDBServerPlugin::GDBServer &native_process, MainLoop &main_loop)
    : LLDBServerPlugin(native_process, main_loop) {
  m_process_manager_up.reset(new ProcessManagerAMDGPU(main_loop));
  m_gdb_server.reset(new GDBRemoteCommunicationServerLLGS(
      m_main_loop, *m_process_manager_up, "amd-gpu.server"));

  m_gdb_server->SetPlugin(this);

  Status error = InitializeAmdDbgApi();
  if (error.Fail()) {
    logAndReportFatalError("{} Failed to initialize debug library: {}",
                           __FUNCTION__, error);
  }
}

LLDBServerPluginAMDGPU::~LLDBServerPluginAMDGPU() {}

void LLDBServerPluginAMDGPU::SendErrorToClient(llvm::StringRef message) {
  m_native_process.SendONotification(message.data(), message.size());
}

llvm::StringRef LLDBServerPluginAMDGPU::GetPluginName() { return "amd-gpu"; }

llvm::StringRef LLDBServerPluginAMDGPU::GetSessionName() {
  return "AMD GPU Session";
}

Status LLDBServerPluginAMDGPU::InitializeAmdDbgApi() {
  LLDB_LOGF(GetLog(GDBRLog::Plugin), "%s called", __FUNCTION__);

  // Initialize AMD Debug API with callbacks
  amd_dbgapi_status_t status = amd_dbgapi_initialize(&s_dbgapi_callbacks);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    return Status::FromErrorStringWithFormat(
        "Failed to initialize AMD debug API: %d", status);
  }

  // Set log level from environment variable if available, otherwise default
  // to warning. Use: AMD_DBGAPI_LOG_LEVEL=verbose
  amd_dbgapi_log_level_t log_level =
      GetAmdDbgApiLogLevelFromEnv().value_or(AMD_DBGAPI_LOG_LEVEL_WARNING);
  amd_dbgapi_set_log_level(log_level);

  m_amd_dbg_api_state = AmdDbgApiState::Initialized;
  return Status();
}

Status LLDBServerPluginAMDGPU::AttachAmdDbgApi() {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "%s called", __FUNCTION__);
  // Attach to the process with AMD Debug API
  amd_dbgapi_status_t status = amd_dbgapi_process_attach(
      reinterpret_cast<amd_dbgapi_client_process_id_t>(
          this), // Use pid_ as client_process_id
      &m_gpu_pid);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    return HandleAmdDbgApiAttachError(
        "Failed to attach to process with AMD debug API", status);
  }
  m_amd_dbg_api_state = AmdDbgApiState::Attached;

  // Get the process notifier
  status =
      amd_dbgapi_process_get_info(m_gpu_pid, AMD_DBGAPI_PROCESS_INFO_NOTIFIER,
                                  sizeof(m_notifier_fd), &m_notifier_fd);

  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    return HandleAmdDbgApiAttachError("Failed to get process notifier", status);
  }
  LLDB_LOGF(log, "Process notifier fd: %d", m_notifier_fd);

  Status error = InstallAmdDbgApiNotifierOnMainLoop();
  if (error.Fail()) {
    return HandleAmdDbgApiAttachError(error.AsCString(),
                                      AMD_DBGAPI_STATUS_ERROR);
  }

  // Query the architecture from the first attached GPU agent.
  llvm::Expected<amd_dbgapi_architecture_id_t> architecture_id =
      QueryAmdGpuArchitectureFromFirstAgent(
          m_gpu_pid, s_dbgapi_callbacks.deallocate_memory);
  if (!architecture_id) {
    std::string error = llvm::toString(architecture_id.takeError());
    return HandleAmdDbgApiAttachError(error.c_str(), AMD_DBGAPI_STATUS_ERROR);
  }
  // The process from LLDB’s PoV is the entire portion of logical GPU bound to
  // the CPU host process. It does not represent a real process on the GPU. The
  // The GPU process is fake and shouldn't fail to launch. Let's abort if we see
  // an error.
  error = CreateGpuProcess(*architecture_id);
  if (error.Fail()) {
    return HandleAmdDbgApiAttachError(error.AsCString(),
                                      AMD_DBGAPI_STATUS_ERROR);
  }

  ProcessEventQueue(AMD_DBGAPI_EVENT_KIND_NONE);

  // Check if the event handler detected a fatal error (e.g. version mismatch)
  if (m_amd_dbg_api_state == AmdDbgApiState::Error) {
    return Status::FromErrorString(
        "AMD GPU runtime version not supported by installed ROCm debug API");
  }

  LLDB_LOGF(log, "%s successfully attached to debug library", __FUNCTION__);
  return Status();
}

Status
LLDBServerPluginAMDGPU::HandleAmdDbgApiAttachError(llvm::StringRef error_msg,
                                                   amd_dbgapi_status_t status) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "%s called", __FUNCTION__);
  // Cleanup any partial initialization
  if (m_amd_dbg_api_state == AmdDbgApiState::Attached) {
    Status error = DetachAmdDbgApi();
    if (error.Fail()) {
      LLDB_LOGF(log, "%s: failed DetachAmdDbgApi: %s", __FUNCTION__,
                error.AsCString());
    }
  }

  // Finalize the AMD Debug API
  amd_dbgapi_status_t finalize_status = amd_dbgapi_finalize();
  if (finalize_status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "amd_dbgapi_finalize failed: %d",
              finalize_status);
  }

  // Reset the state to error state
  m_amd_dbg_api_state = AmdDbgApiState::Error;

  // Return a status with the error message and additional context
  return Status::FromErrorStringWithFormat(
      "AMD Debug API attach failed: %s (status: %s)", error_msg.data(),
      AmdDbgApiStatusToString(status));
}

Status LLDBServerPluginAMDGPU::DetachAmdDbgApi() {
  LLDB_LOGF(GetLog(GDBRLog::Plugin), "%s called", __FUNCTION__);

  if (m_amd_dbg_api_state == AmdDbgApiState::Detached) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "%s -- already detached from process",
              __FUNCTION__);
    return Status();
  }

  amd_dbgapi_status_t status = amd_dbgapi_process_detach(m_gpu_pid);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    return Status::FromErrorStringWithFormat(
        "Failed to detach from process: %d", status);
  }
  m_gpu_pid = AMD_DBGAPI_PROCESS_NONE;
  m_notifier_fd = INVALID_NOTIFIER_ID;

  m_amd_dbg_api_state = AmdDbgApiState::Detached;
  return Status();
}

void LLDBServerPluginAMDGPU::HandleNotifierDataReady() {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "{}: m_notifier_fd data is ready", __FUNCTION__);
  char buf[256];
  ssize_t bytesRead = 0;

  // Read the data from the notifier fd. The data is just used to signal
  // that there is an event to process and does not have any meaning.
  // The actual event is processed in the call to ProcessEventQueue below.
  do {
    bytesRead = read(m_notifier_fd, buf, sizeof(buf));
  } while (bytesRead == -1 && errno == EINTR);

  // Log the error if the notifier read failed, but we can still try to process
  // the events.
  if (bytesRead == -1)
    LLDB_LOG(log, "Notifier descriptor read failed: {}", strerror(errno));

  if (llvm::Error err = RunAmdDbgApiCommand([this]() {
        return amd_dbgapi_process_set_progress(m_gpu_pid,
                                               AMD_DBGAPI_PROGRESS_NO_FORWARD);
      }))
    LLDB_LOG_ERROR(log, std::move(err),
                   "Failed to disable forward progress: {0}");

  ProcessEventQueue(AMD_DBGAPI_EVENT_KIND_NONE);

  if (llvm::Error err = RunAmdDbgApiCommand([this]() {
        return amd_dbgapi_process_set_progress(m_gpu_pid,
                                               AMD_DBGAPI_PROGRESS_NORMAL);
      }))
    LLDB_LOG_ERROR(log, std::move(err),
                   "Failed to enable forward progress: {0}");
}

std::optional<GPUPluginConnectionInfo>
LLDBServerPluginAMDGPU::CreateConnection() {
  std::lock_guard<std::mutex> guard(m_connect_mutex);
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "%s called", __PRETTY_FUNCTION__);
  if (m_is_connected) {
    LLDB_LOGF(log, "%s already connected", __PRETTY_FUNCTION__);
    return std::nullopt;
  }
  if (m_is_listening) {
    LLDB_LOGF(log, "%s already listening", __PRETTY_FUNCTION__);
    return std::nullopt;
  }
  m_is_listening = true;
  LLDB_LOGF(log, "%s trying to listen on port 0", __PRETTY_FUNCTION__);
  llvm::Expected<std::unique_ptr<TCPSocket>> sock =
      Socket::TcpListen("localhost:0", 5);
  if (sock) {
    GPUPluginConnectionInfo connection_info;
    const uint16_t listen_port = (*sock)->GetLocalPortNumber();
    connection_info.connect_url =
        llvm::formatv("connect://localhost:{}", listen_port);
    LLDB_LOGF(log, "%s listening to %u", __PRETTY_FUNCTION__, listen_port);

    // Store the socket in the member variable to keep it alive
    m_listen_socket = std::move(*sock);
    auto extra_args =
        llvm::formatv("gpu-url:connect://localhost:{};", listen_port);
    m_is_connected = false;
    llvm::Expected<std::vector<MainLoopBase::ReadHandleUP>> res =
        m_listen_socket->Accept(
            m_main_loop, [this](std::unique_ptr<Socket> socket) {
              // Stop the waves of a program that ran before the attach, before
              // lldb asks why the GPU stopped.
              if (std::exchange(m_stop_waves_on_connect, false))
                StopWavesAfterAttach();
              Log *log = GetLog(GDBRLog::Plugin);
              LLDB_LOGF(log, "LLDBServerPluginAMDGPU::CreateConnection() "
                             "initializing connection");
              std::unique_ptr<Connection> connection_up(
                  new ConnectionFileDescriptor(std::move(socket)));
              this->m_gdb_server->InitializeConnection(
                  std::move(connection_up));
              m_is_connected = true;
            });
    if (res) {
      m_read_handles = std::move(*res);
    } else {
      LLDB_LOGF(
          log,
          "LLDBServerPluginAMDGPU::GetConnectionURL() failed to accept: %s",
          llvm::toString(res.takeError()).c_str());
    }

    connection_info.synchronous = true;
    return connection_info;
  } else {
    std::string error = llvm::toString(sock.takeError());
    LLDB_LOGF(log, "%s failed to listen to localhost:0: %s",
              __PRETTY_FUNCTION__, error.c_str());
  }
  m_is_listening = false;
  return std::nullopt;
}

Status LLDBServerPluginAMDGPU::InstallAmdDbgApiNotifierOnMainLoop() {
  Status error;
  LLDBServerPluginAMDGPU *amdGPUPlugin = this;
  m_gpu_event_io_obj_sp = std::make_shared<GPUIOObject>(m_notifier_fd);
  m_gpu_event_read_up = m_main_loop.RegisterReadObject(
      m_gpu_event_io_obj_sp,
      [amdGPUPlugin](MainLoopBase &) {
        amdGPUPlugin->HandleNotifierDataReady();
      },
      error);
  return error;
}

Status LLDBServerPluginAMDGPU::CreateGpuProcess(
    amd_dbgapi_architecture_id_t architecture_id) {
  ProcessManagerAMDGPU *manager =
      (ProcessManagerAMDGPU *)m_process_manager_up.get();
  manager->m_debugger = this;
  manager->m_architecture_id = architecture_id;

  // During initialization, there might be no code objects loaded, so we don't
  // have anything tangible to use as the identifier or file for the GPU
  // process. Thus, we create a fake process and we pretend we just launched it.
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "%s faking launch...", __FUNCTION__);
  ProcessLaunchInfo info;
  info.GetFlags().Set(eLaunchFlagStopAtEntry | eLaunchFlagDebug |
                      eLaunchFlagDisableASLR);
  Args args;
  args.AppendArgument("/pretend/path/to/amdgpu");
  info.SetArguments(args, true);
  info.GetEnvironment() = Host::GetEnvironment();
  info.SetProcessID(m_gpu_pid.handle);
  m_gdb_server->SetLaunchInfo(info);

  Status status = m_gdb_server->LaunchProcess();
  if (status.Success())
    GetGPUProcess()->UpdateThreads();

  return status;
}

bool LLDBServerPluginAMDGPU::ReadyToAttachDebugLibrary() {
  return m_amd_dbg_api_state == AmdDbgApiState::Initialized;
}

bool LLDBServerPluginAMDGPU::ReadyToSetGpuLoaderBreakpointByAddress() {
  return m_wait_for_gpu_internal_bp_stop && m_gpu_internal_bp.has_value();
}

GPUActions LLDBServerPluginAMDGPU::SetConnectionInfo() {
  GPUActions actions = GetNewGPUAction();
  actions.connect_info = CreateConnection();
  actions.session_name = GetSessionName();
  return actions;
}

void LLDBServerPluginAMDGPU::StopWavesAfterAttach() {
  ProcessAMDGPU *process = GetGPUProcess();
  // Without forward progress, the waves stop much faster when there are many.
  amd_dbgapi_process_set_progress(m_gpu_pid, AMD_DBGAPI_PROGRESS_NO_FORWARD);
  // Wait for every wave to stop, as attaching to a native process waits for
  // every thread.
  llvm::Expected<bool> stopped = process->AdvanceStopAllWaves();
  while (stopped && !*stopped) {
    pollfd notifier = {m_notifier_fd, POLLIN, 0};
    poll(&notifier, 1, -1);
    char buf[256];
    (void)read(m_notifier_fd, buf, sizeof(buf));
    ProcessEventQueue(AMD_DBGAPI_EVENT_KIND_NONE);
    stopped = process->AdvanceStopAllWaves();
  }
  amd_dbgapi_process_set_progress(m_gpu_pid, AMD_DBGAPI_PROGRESS_NORMAL);
  if (!stopped)
    LLDB_LOG_ERROR(GetLog(GDBRLog::Plugin), stopped.takeError(),
                   "Failed to stop the waves: {0}");
  else
    process->DidStopWavesAfterAttach();
}

GPUActions LLDBServerPluginAMDGPU::SetGpuLoaderBreakpointByAddress() {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "%s Requesting gpu breakpoint at 0x%p", __FUNCTION__,
            (void *)m_gpu_internal_bp->addr);
  assert(!kSetDbgApiBreakpointByName);
  GPUActions actions = GetNewGPUAction();

  GPUBreakpointByAddress bp_addr;
  bp_addr.load_address = m_gpu_internal_bp->addr;

  GPUBreakpointInfo bp;
  bp.identifier = kGpuLoaderBreakpointIdentifier;
  bp.addr_info.emplace(bp_addr);

  std::vector<GPUBreakpointInfo> breakpoints;
  breakpoints.emplace_back(std::move(bp));

  actions.breakpoints = std::move(breakpoints);
  m_wait_for_gpu_internal_bp_stop = false;
  return actions;
}

std::optional<GPUActions> LLDBServerPluginAMDGPU::NativeProcessIsStopping() {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "%s called", __FUNCTION__);

  if (ReadyToAttachDebugLibrary()) {
    Status error = AttachAmdDbgApi();
    if (error.Fail()) {
      LLDB_LOGF(log, "%s failed to attach debug library: %s", __FUNCTION__,
                error.AsCString());
      return std::nullopt;
    }
    // The runtime loaded before the attach, so no loader breakpoint reports
    // it. Read its code objects and connect; the waves stop when lldb connects.
    if (m_amd_dbg_api_state == AmdDbgApiState::RuntimeLoaded) {
      if (!GetGPUProcess()->UpdateCodeObjectList())
        return std::nullopt;
      GPUActions actions = SetConnectionInfo();
      actions.load_libraries = GetGPUProcess()->HasDyldChangesToReport();
      m_stop_waves_on_connect = true;
      return actions;
    }
  }

  if (ReadyToSetGpuLoaderBreakpointByAddress()) {
    return SetGpuLoaderBreakpointByAddress();
  }

  // Remember the stop before sending it to LLDB. If the breakpoint-hit
  // packet never arrives, we must not silently run past the loader.
  if (!m_gpu_internal_bp || m_loader_stop || !GetGPUProcess() ||
      m_amd_dbg_api_state != AmdDbgApiState::RuntimeLoaded)
    return std::nullopt;

  NativeProcessProtocol *host = GetNativeProcess();
  NativeThreadProtocol *thread = host ? host->GetCurrentThread() : nullptr;
  ThreadStopInfo info;
  std::string description;
  if (thread && thread->GetStopReason(info, description) &&
      info.reason == eStopReasonBreakpoint &&
      thread->GetRegisterContext().GetPC() == m_gpu_internal_bp->addr)
    m_loader_stop = LoaderStop{host->GetID()};
  return std::nullopt;
}

bool LLDBServerPluginAMDGPU::HandleGPUInternalBreakpointHit(
    const GPUInternalBreakpointInfo &bp) {
  LLDB_LOGF(GetLog(GDBRLog::Plugin), "Hit %u at address: 0x%" PRIx64,
            kGpuLoaderBreakpointIdentifier, bp.addr);
  if (m_loader_stop && m_loader_stop->state != LoaderStop::AwaitingHit)
    return false;

  amd_dbgapi_breakpoint_action_t action;
  amd_dbgapi_status_t status = amd_dbgapi_report_breakpoint_hit(
      bp.breakpoint_id, reinterpret_cast<amd_dbgapi_client_thread_id_t>(this),
      &action);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin),
              "amd_dbgapi_report_breakpoint_hit failed: %d", status);
    return false;
  }

  if (action == AMD_DBGAPI_BREAKPOINT_ACTION_RESUME) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "AMD_DBGAPI_BREAKPOINT_ACTION_RESUME");
    m_loader_stop.reset();
    return true;
  }
  if (action != AMD_DBGAPI_BREAKPOINT_ACTION_HALT) {
    LLDB_LOGF(GetLog(GDBRLog::Plugin), "Unknown action: %d", action);
    return false;
  }
  LLDB_LOGF(GetLog(GDBRLog::Plugin), "AMD_DBGAPI_BREAKPOINT_ACTION_HALT");

  // Read the new modules now, but leave their event unacknowledged
  // until LLDB has resolved and installed pending breakpoints.
  constexpr amd_dbgapi_event_kind_t update_kind =
      AMD_DBGAPI_EVENT_KIND_CODE_OBJECT_LIST_UPDATED;
  AmdDbgApiEventSet events =
      ProcessEventQueue(update_kind, ProcessEventExclusive);
  amd_dbgapi_event_id_t update_id = events.HasEvent(update_kind)
                                        ? events.GetLastEventID()
                                        : AMD_DBGAPI_EVENT_NONE;
  m_loader_stop = LoaderStop{GetNativeProcess()->GetID(), update_id};
  if (m_gpu_stop_error.Fail() || !update_id.handle ||
      !GetGPUProcess()->HandleDebugEvent(update_id, update_kind)) {
    SetErrorState();
    return false;
  }
  m_loader_stop->state = LoaderStop::UpdateHeld;
  return true;
}

// A partial stop cannot be resumed safely. End the GPU debug session and
// hold the host so neither connection waits for a stop that cannot arrive.
void LLDBServerPluginAMDGPU::GPUStopFailed(Status error) {
  m_gpu_stop_error = Status::FromErrorStringWithFormatv(
      "Cannot stop GPU waves: {0}. Restart the inferior.", error);
  m_gpu_event_read_up.reset();
  std::string message = llvm::formatv("{0}\n", m_gpu_stop_error);
  m_gdb_server->SendONotification(message.data(), message.size());
  GetGPUProcess()->SetExitStatus(WaitStatus(WaitStatus::Exit, 1), true);
  HaltNativeProcessIfNeeded();
}

Status LLDBServerPluginAMDGPU::NativeProcessWillResume(lldb::pid_t pid) {
  if (m_gpu_stop_error.Fail())
    return m_gpu_stop_error.Clone();
  if (!m_loader_stop || m_loader_stop->pid != pid)
    return Status();

  // A missing hit request or a lost load_libraries reply leaves the host
  // at the loader without giving LLDB a chance to install breakpoints.
  if (m_loader_stop->state == LoaderStop::AwaitingHit ||
      (m_loader_stop->state == LoaderStop::UpdateHeld &&
       GetGPUProcess()->HasDyldChangesToReport())) {
    m_loader_stop->state = LoaderStop::Failed;
    SetErrorState();
    if (!IsConnected())
      return Status::FromErrorString("GPU loader breakpoint failed. Continue "
                                     "to run without GPU debugging.");
  }
  if (m_loader_stop->state != LoaderStop::Failed)
    return FinishLoaderBreakpoint();

  // On the first load there is no GPU target for the user to detach.
  // Once connected, the client must remove its breakpoints before detach.
  if (!IsConnected())
    return GetGPUProcess()->Detach();
  return Status::FromErrorString(
      "GPU loader failed. Detach the GPU before continuing.");
}

Status LLDBServerPluginAMDGPU::FinishLoaderBreakpoint() {
  if (!m_loader_stop)
    return Status();

  // ROCdbgapi requires pending breakpoints to be installed before we
  // acknowledge the update. Never submit the same handle twice on retry.
  amd_dbgapi_event_id_t update_id =
      std::exchange(m_loader_stop->update_id, AMD_DBGAPI_EVENT_NONE);
  if (update_id.handle) {
    m_loader_stop->state = LoaderStop::AwaitingResume;
    if (llvm::Error err = RunAmdDbgApiCommand(
            [update_id] { return amd_dbgapi_event_processed(update_id); })) {
      m_loader_stop->state = LoaderStop::Failed;
      SetErrorState();
      return Status::FromError(std::move(err));
    }
  }

  ProcessEventQueue(AMD_DBGAPI_EVENT_KIND_NONE);
  if (m_gpu_stop_error.Fail())
    return m_gpu_stop_error.Clone();
  if (m_loader_stop)
    return Status::FromErrorString(
        "Waiting for ROCdbgapi loader resume permission");
  return Status();
}

bool LLDBServerPluginAMDGPU::IsLoaderResumeEvent(
    amd_dbgapi_event_id_t event_id) const {
  if (!m_loader_stop || m_loader_stop->state != LoaderStop::AwaitingResume)
    return false;

  amd_dbgapi_client_thread_id_t owner;
  amd_dbgapi_status_t status = amd_dbgapi_event_get_info(
      event_id, AMD_DBGAPI_EVENT_INFO_CLIENT_THREAD, sizeof(owner), &owner);
  if (status != AMD_DBGAPI_STATUS_SUCCESS ||
      reinterpret_cast<const LLDBServerPluginAMDGPU *>(owner) != this)
    return false;

  amd_dbgapi_breakpoint_id_t breakpoint_id;
  status = amd_dbgapi_event_get_info(event_id, AMD_DBGAPI_EVENT_INFO_BREAKPOINT,
                                     sizeof(breakpoint_id), &breakpoint_id);
  return status == AMD_DBGAPI_STATUS_SUCCESS &&
         breakpoint_id.handle == m_gpu_internal_bp->breakpoint_id.handle;
}

AmdDbgApiEventSet LLDBServerPluginAMDGPU::ProcessEventQueue(
    amd_dbgapi_event_kind_t until_event_kind,
    EventBoundaryType event_boundary) {
  LLDB_LOGF(GetLog(GDBRLog::Plugin), "Processing event queue");
  ProcessAMDGPU *process = GetGPUProcess();
  AmdDbgApiEventSet events;
  while (true) {
    amd_dbgapi_event_id_t event_id;
    amd_dbgapi_event_kind_t event_kind;
    amd_dbgapi_status_t status = amd_dbgapi_process_next_pending_event(
        m_gpu_pid, &event_id, &event_kind);

    if (status != AMD_DBGAPI_STATUS_SUCCESS) {
      if (process->IsRunning())
        GPUStopFailed(Status::FromErrorString(AmdDbgApiStatusToString(status)));
      return events;
    }

    if (event_kind == AMD_DBGAPI_EVENT_KIND_NONE)
      break;
    events.SetLastEvent(event_id, event_kind);
    if (event_kind == until_event_kind &&
        event_boundary == ProcessEventExclusive)
      break;

    const bool handled = process->HandleDebugEvent(event_id, event_kind);
    const bool resume_loader =
        event_kind == AMD_DBGAPI_EVENT_KIND_BREAKPOINT_RESUME &&
        IsLoaderResumeEvent(event_id);
    const bool is_wave_event =
        event_kind == AMD_DBGAPI_EVENT_KIND_WAVE_STOP ||
        event_kind == AMD_DBGAPI_EVENT_KIND_WAVE_COMMAND_TERMINATED;
    status = amd_dbgapi_event_processed(event_id);
    if (is_wave_event && (!handled || status != AMD_DBGAPI_STATUS_SUCCESS)) {
      GPUStopFailed(Status::FromErrorString("GPU wave event failed"));
      return events;
    }
    if (resume_loader && status == AMD_DBGAPI_STATUS_SUCCESS)
      m_loader_stop.reset();
    if (event_kind == until_event_kind)
      break;
  }

  // The notifier and loader consume the same queue. Either may have
  // received the only notification of a GPU breakpoint.
  if (events.HasWaveStopEvent() || process->IsStoppingAllWaves()) {
    if (Status error = process->Halt(); error.Fail())
      GPUStopFailed(std::move(error));
  }
  LLDB_LOGF(GetLog(GDBRLog::Plugin), "Processed events: %s",
            events.ToString().c_str());
  return events;
}

void LLDBServerPluginAMDGPU::FreeDbgApiClientMemory(void *mem) {
  s_dbgapi_callbacks.deallocate_memory(mem);
}

void LLDBServerPluginAMDGPU::GpuRuntimeDidLoad() {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "%s called", __FUNCTION__);
  if (m_amd_dbg_api_state == AmdDbgApiState::RuntimeLoaded) {
    LLDB_LOGF(log, "%s -- runtime loaded event already handled", __FUNCTION__);
    return;
  }

  m_amd_dbg_api_state = AmdDbgApiState::RuntimeLoaded;
}

llvm::Expected<GPUPluginBreakpointHitResponse>
LLDBServerPluginAMDGPU::BreakpointWasHit(GPUPluginBreakpointHitArgs &args) {
  Log *log = GetLog(GDBRLog::Plugin);

  if (m_gpu_stop_error.Fail())
    return m_gpu_stop_error.ToError();

  // Ignore further hits after a version mismatch or loader failure.
  GPUPluginBreakpointHitResponse response(GetNewGPUAction());
  if (m_amd_dbg_api_state == AmdDbgApiState::Error) {
    LLDB_LOGF(log, "%s: GPU plugin in error state, ignoring breakpoint hit",
              __FUNCTION__);
    return response;
  }

  LLDB_LOG(log, "LLDBServerPluginAMDGPU::BreakpointWasHit({0}):\nJSON:\n{1}",
           args.breakpoint.identifier, toJSON(args));
  if (args.breakpoint.identifier != kGpuLoaderBreakpointIdentifier)
    return response;

  // Make sure the breakpoint address matches the expected value when we set
  // it by name.
  if (!m_gpu_internal_bp ||
      (kSetDbgApiBreakpointByName && args.symbol_values.empty()))
    return llvm::createStringError("Missing GPU loader breakpoint");
  if (kSetDbgApiBreakpointByName &&
      args.symbol_values.front().value != m_gpu_internal_bp->addr) {
    LLDB_LOG(log,
             "Breakpoint {0} ({1:x}) does not match expected breakpoint "
             "address value: {2:x}",
             kSetDbgApiBreakpointByName,
             args.symbol_values.front().value.value_or(0),
             m_gpu_internal_bp->addr);
    return llvm::createStringError(
        "Breakpoint address does not match expected value from ROCdbgapi");
  }

  if (!HandleGPUInternalBreakpointHit(*m_gpu_internal_bp))
    return llvm::createStringError(
        "Failed to handle ROCdbgapi loader breakpoint");
  if (!GetGPUProcess()->HasDyldChangesToReport())
    return response;

  // The host stays at the breakpoint until LLDB has loaded the modules.
  response.actions.load_libraries = true;
  if (IsConnected() || m_is_listening)
    return response;

  response.actions.connect_info = CreateConnection();
  if (!response.actions.connect_info)
    return llvm::createStringError("Failed to create GPU connection");
  response.actions.session_name = GetSessionName();
  response.auto_resume_native = false;
  return response;
}

std::optional<LLDBSettings> LLDBServerPluginAMDGPU::GetLLDBSettings() {
  LLDBSettings settings;
  settings.gpu_plugin_name = GetPluginName();
  settings.dyld_plugin_name = "gdb-remote-gpu";
  settings.send_dyld_packet_to_gpu = false;
  return settings;
}

std::optional<GPUDynamicLoaderResponse>
LLDBServerPluginAMDGPU::GetGPUDynamicLoaderLibraryInfos(
    const GPUDynamicLoaderArgs &args) {
  if (ProcessAMDGPU *process = GetGPUProcess())
    return process->GetGPUDynamicLoaderLibraryInfos(args);
  return std::nullopt;
}

void LLDBServerPluginAMDGPU::NativeProcessDidExit(
    const WaitStatus &exit_status) {
  if (m_loader_stop && m_loader_stop->update_id.handle)
    amd_dbgapi_event_processed(m_loader_stop->update_id);
  m_loader_stop.reset();
  m_gpu_event_read_up.reset();
  ProcessAMDGPU *gpu_process = GetGPUProcess();
  if (gpu_process)
    gpu_process->HandleNativeProcessExit(exit_status);
}

GPUActions LLDBServerPluginAMDGPU::GetInitializeActions() {
  GPUActions init_actions = GetNewGPUAction();

  if (kSetDbgApiBreakpointByName) {
    GPUBreakpointByName bp_name;
    bp_name.function_name = kSetDbgApiBreakpointByName;

    GPUBreakpointInfo bp;
    bp.identifier = kGpuLoaderBreakpointIdentifier;
    bp.name_info = std::move(bp_name);
    bp.symbol_names = {kSetDbgApiBreakpointByName};
    init_actions.breakpoints.emplace_back(std::move(bp));
  }

  return init_actions;
}
