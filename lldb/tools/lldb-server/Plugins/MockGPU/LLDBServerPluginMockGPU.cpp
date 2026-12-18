//===-- LLDBServerPluginMockGPU.cpp -----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LLDBServerPluginMockGPU.h"
#include "ProcessMockGPU.h"
#include "lldb/Host/common/TCPSocket.h"
#include "llvm/Support/Error.h"
#include "Plugins/Process/gdb-remote/ProcessGDBRemoteLog.h"
#include "Plugins/Process/gdb-remote/GDBRemoteCommunicationServerLLGS.h"
#include "lldb/Host/posix/ConnectionFileDescriptorPosix.h"

#include <chrono>
#include <cstdlib>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::lldb_server;
using namespace lldb_private::process_gdb_remote;

enum {
  BreakpointIDFirstStop = 1,
  BreakpointIDInitialize = 2,
  BreakpointIDShlibLoad = 3,
  BreakpointIDThirdStop = 4,
  BreakpointIDResumeAndWaitForResume = 5,
  BreakpointIDWaitForStop = 6,
  BreakpointIDHaltNativeProcess = 7,
  BreakpointIDStopGPUWhenRunning = 8,
  BreakpointIDDyldStopGPUWhenRunning = 9
};

LLDBServerPluginMockGPU::LLDBServerPluginMockGPU(
  LLDBServerPlugin::GDBServer &native_process, MainLoop &main_loop)
    : LLDBServerPlugin(native_process, main_loop) {
  m_process_manager_up.reset(new ProcessMockGPU::Manager(m_main_loop));
  m_gdb_server.reset(new GDBRemoteCommunicationServerLLGS(
      m_main_loop, *m_process_manager_up, "mock-gpu.server"));
  
  m_gdb_server->SetPlugin(this);

  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "LLDBServerPluginMockGPU::LLDBServerPluginMockGPU() faking launch...");
  ProcessLaunchInfo info;
  info.GetFlags().Set(eLaunchFlagStopAtEntry | eLaunchFlagDebug |
                      eLaunchFlagDisableASLR);
  Args args;
  args.AppendArgument("/pretend/path/to/mockgpu");
  args.AppendArgument("--option1");
  args.AppendArgument("--option2");
  args.AppendArgument("--option3");
  info.SetArguments(args, true);
  info.GetEnvironment() = Host::GetEnvironment();
  m_gdb_server->SetLaunchInfo(info);
  Status error = m_gdb_server->LaunchProcess();
  if (error.Fail()) {
    LLDB_LOGF(log, "LLDBServerPluginMockGPU::LLDBServerPluginMockGPU() failed to launch: %s", error.AsCString());
  } else {
    LLDB_LOGF(log, "LLDBServerPluginMockGPU::LLDBServerPluginMockGPU() launched successfully");
  }
}

LLDBServerPluginMockGPU::~LLDBServerPluginMockGPU() {
  CloseFDs();
}

llvm::StringRef LLDBServerPluginMockGPU::GetPluginName() {
  return "mock-gpu";
}

void LLDBServerPluginMockGPU::CloseFDs() {
  if (m_fds[0] != -1) {
    close(m_fds[0]);
    m_fds[0] = -1;
  }
  if (m_fds[1] != -1) {
    close(m_fds[1]);
    m_fds[1] = -1;
  }
}

int LLDBServerPluginMockGPU::GetEventFileDescriptorAtIndex(size_t idx) {
  if (idx != 0)
    return -1;
  if (m_fds[0] == -1) {
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, m_fds) == -1) {
      m_fds[0] = -1;
      m_fds[1] = -1;
    }
  }
  return m_fds[0];
}


bool LLDBServerPluginMockGPU::HandleEventFileDescriptorEvent(int fd) { 
  if (fd == m_fds[0]) {
    char buf[1];
    // Read 1 bytes from the fd
    read(m_fds[0], buf, sizeof(buf));
    return true;
  }
  return false;
}


std::optional<GPUPluginConnectionInfo> LLDBServerPluginMockGPU::CreateConnection() {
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
    connection_info.connect_url = llvm::formatv("connect://localhost:{}", 
                                                listen_port);
    // Tests set LLDB_MOCK_GPU_CONNECT_URL to advertise a URL that lldb
    // can't connect to.
    if (const char *url = std::getenv("LLDB_MOCK_GPU_CONNECT_URL"))
      connection_info.connect_url = url;
    connection_info.copy_cpu_breakpoints_during_attaching = true;
    // Tests set LLDB_MOCK_GPU_SYNCHRONOUS_CONNECT to have lldb wait for the
    // GPU's first stop, as it does for the AMDGPU plug-in.
    connection_info.synchronous =
        std::getenv("LLDB_MOCK_GPU_SYNCHRONOUS_CONNECT") != nullptr;
    LLDB_LOGF(log, "%s listening to %u", __PRETTY_FUNCTION__, listen_port);
    
    m_listen_socket = std::move(*sock);
    m_is_connected = false;
    auto res = m_listen_socket->Accept(m_main_loop, [this](std::unique_ptr<Socket> socket) {
      std::unique_ptr<Connection> connection_up(new ConnectionFileDescriptor(std::move(socket)));
      this->m_gdb_server->InitializeConnection(std::move(connection_up));
      m_is_connected = true;
    });
    if (res) {
      m_read_handles = std::move(*res);
    } else {
      LLDB_LOGF(log, "MockGPU failed to accept: %s", llvm::toString(res.takeError()).c_str());
    }
    
    return connection_info;
  } else {
    std::string error = llvm::toString(sock.takeError());
    LLDB_LOGF(log, "%s failed to listen to localhost:0: %s", 
              __PRETTY_FUNCTION__, error.c_str());
  }
  m_is_listening = false;
  return std::nullopt;
}

std::optional<GPUActions> LLDBServerPluginMockGPU::NativeProcessIsStopping() {
  NativeProcessProtocol *native_process = m_native_process.GetCurrentProcess();
  static bool first_time = true;
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "%d stop id ", native_process->GetStopID());
  if (first_time) {
    first_time = false;
    GPUActions actions = GetNewGPUAction();
    GPUBreakpointInfo bp;
    bp.identifier = BreakpointIDFirstStop;
    bp.name_info = {"a.out", "gpu_first_stop"};
    actions.breakpoints.emplace_back(std::move(bp));
    return actions;
  }
  // Show that we can return a valid GPUActions object from a stop event.
  if (native_process->GetStopID() == 3) {
    GPUActions actions = GetNewGPUAction();
    GPUBreakpointInfo bp;
    bp.identifier = BreakpointIDThirdStop;
    bp.name_info = {"a.out", "gpu_third_stop"};
    actions.breakpoints.emplace_back(std::move(bp));
    return actions;
  }
  return std::nullopt;
}

ProcessMockGPU *LLDBServerPluginMockGPU::GetGPUProcess() const {
  NativeProcessProtocol *process = m_gdb_server->GetCurrentProcess();
  return static_cast<ProcessMockGPU *>(process);
}

void LLDBServerPluginMockGPU::NativeProcessDidExit(
    const WaitStatus &exit_status) {
  // Tell the GPU process to exit
  if (auto *process = GetGPUProcess())
    process->HandleNativeProcessExit(exit_status);
}

llvm::Expected<GPUPluginBreakpointHitResponse>
LLDBServerPluginMockGPU::BreakpointWasHit(GPUPluginBreakpointHitArgs &args) {
  const auto bp_identifier = args.breakpoint.identifier;
  Log *log = GetLog(GDBRLog::Plugin);
  if (log) {
    std::string json_string;
    llvm::raw_string_ostream os(json_string);
    os << toJSON(args);
    LLDB_LOGF(log, "LLDBServerPluginMockGPU::BreakpointWasHit(%u):\nJSON:\n%s", 
              bp_identifier, json_string.c_str());
  }
  NativeProcessProtocol *gpu_process = m_gdb_server->GetCurrentProcess();
  GPUPluginBreakpointHitResponse response(GetNewGPUAction());
  if (bp_identifier == BreakpointIDInitialize) {
    response.disable_bp = true;
    LLDB_LOGF(log, "LLDBServerPluginMockGPU::BreakpointWasHit(%u) disabling breakpoint", 
              bp_identifier);
    response.actions.connect_info = CreateConnection();
    response.actions.session_name = "Mock GPU Session";

    // We asked for the symbol "gpu_shlib_load" to be delivered as a symbol
    // value when the "gpu_initialize" breakpoint was set. So we will use this
    // to set a breakpoint by address to test setting breakpoints by address.
    std::optional<uint64_t> gpu_shlib_load_addr = 
        args.GetSymbolValue("gpu_shlib_load");
    if (gpu_shlib_load_addr) {
      GPUBreakpointInfo bp;
      bp.identifier = BreakpointIDShlibLoad;
      bp.addr_info = {*gpu_shlib_load_addr};
      bp.symbol_names.push_back("g_shlib_list");
      bp.symbol_names.push_back("invalid_symbol");
      response.actions.breakpoints.emplace_back(std::move(bp));
    }
  } else if (bp_identifier == BreakpointIDShlibLoad) {
    // Tell the native process to tell the GPU process to load libraries.
    response.actions.load_libraries = true;
  } else if (bp_identifier == BreakpointIDThirdStop) {
    // Tell the native process to tell the GPU process to load libraries.
    response.actions.load_libraries = true;
  } else if (bp_identifier == BreakpointIDResumeAndWaitForResume) {
    response.actions.resume_gpu_process = true;
    response.actions.wait_for_gpu_process_to_resume = true;
    response.actions.stop_id = gpu_process->GetNextStopID();
  } else if (bp_identifier == BreakpointIDWaitForStop) {
    // Update the stop ID to make sure it reflects the fact that we will need
    // to stop at the next stop ID.
    response.actions.stop_id = gpu_process->GetNextStopID();
    response.actions.wait_for_gpu_process_to_stop = true;
    // Simulate a long wait for the GPU process to stop.
    std::thread resume_after_delay_thread([gpu_process]{
      sleep(5);
      static_cast<ProcessMockGPU *>(gpu_process)->StopWith(eStopReasonTrace);
    });
    resume_after_delay_thread.detach();
  } else if (bp_identifier == BreakpointIDHaltNativeProcess) {
    // Halt the native process while it runs, as a GPU plug-in does when its
    // GPU stops. It stays stopped at this breakpoint until the client resumes
    // it. Wait out a single step as well: an interrupt that comes during one
    // can be lost to the stop that ends the step.
    WhenRunning([this] { return m_native_process.GetCurrentProcess(); },
                [this] { HaltNativeProcessIfNeeded(); });
  } else if (bp_identifier == BreakpointIDStopGPUWhenRunning) {
    // Make the GPU stop on its own once it runs, as a real GPU does at a
    // breakpoint or an exception.
    WhenRunning([this] { return GetGPUProcess(); },
                [this] {
                  GetGPUProcess()->StopWith(eStopReasonException, 0,
                                            "mock GPU exception");
                });
  } else if (bp_identifier == BreakpointIDDyldStopGPUWhenRunning) {
    // Make the GPU stop to report new code objects once it runs, as a real
    // GPU does when its driver loads code. The client loads the libraries and
    // resumes the GPU without stopping publicly. The native process waits
    // here for that stop, so it comes during a step the native process takes.
    response.actions.stop_id = gpu_process->GetStopID() + 1;
    response.actions.wait_for_gpu_process_to_stop = true;
    WhenRunning(
        [this] { return GetGPUProcess(); },
        [this] { GetGPUProcess()->StopWith(eStopReasonDynamicLoader); });
  }

  return response;
}

void LLDBServerPluginMockGPU::WhenRunning(
    std::function<NativeProcessProtocol *()> get_process,
    std::function<void()> fn) {
  NativeProcessProtocol *native_process = m_native_process.GetCurrentProcess();
  if (!native_process || !native_process->IsAlive())
    return;
  NativeProcessProtocol *process = get_process();
  if (process && process->GetState() == eStateRunning) {
    fn();
    return;
  }
  m_main_loop.AddCallback(
      [this, get_process, fn](MainLoopBase &) { WhenRunning(get_process, fn); },
      std::chrono::milliseconds(100));
}

GPUActions LLDBServerPluginMockGPU::GetInitializeActions() {
  GPUActions init_actions = GetNewGPUAction();
  {
    GPUBreakpointInfo bp;
    bp.identifier = BreakpointIDInitialize;
    bp.name_info = {"a.out", "gpu_initialize"};  
    bp.symbol_names.push_back("gpu_shlib_load");
    init_actions.breakpoints.emplace_back(std::move(bp));
  }
  {
    GPUBreakpointInfo bp;
    bp.identifier = BreakpointIDResumeAndWaitForResume;
    bp.name_info = {"a.out", "gpu_resume_and_wait_for_resume"};
    init_actions.breakpoints.emplace_back(std::move(bp));
  }
  {
    GPUBreakpointInfo bp;
    bp.identifier = BreakpointIDWaitForStop;
    bp.name_info = {"a.out", "gpu_wait_for_stop"};
    init_actions.breakpoints.emplace_back(std::move(bp));
  }
  {
    GPUBreakpointInfo bp;
    bp.identifier = BreakpointIDHaltNativeProcess;
    bp.name_info = {"a.out", "gpu_halt_native_process"};
    init_actions.breakpoints.emplace_back(std::move(bp));
  }
  {
    GPUBreakpointInfo bp;
    bp.identifier = BreakpointIDStopGPUWhenRunning;
    bp.name_info = {"a.out", "gpu_stop_when_running"};
    init_actions.breakpoints.emplace_back(std::move(bp));
  }
  {
    GPUBreakpointInfo bp;
    bp.identifier = BreakpointIDDyldStopGPUWhenRunning;
    bp.name_info = {"a.out", "gpu_dyld_stop_when_running"};
    init_actions.breakpoints.emplace_back(std::move(bp));
  }
  // Add some symbols to the GPU actions that should be delivered to the
  // LLDBServerPluginsMockGPU instance via the jGPUPluginSymbols packet on the
  // CPU GDB remote connection.
  init_actions.symbol_names.push_back("gpu_shlib_load");
  init_actions.symbol_names.push_back("invalid_name_that_wont_be_found");
  return init_actions;
}

/// This function is here to allow us to test if the shared libraries can be
/// fetched over the CPU GDB remote connection. It just forwards to our 
/// ProcessMockGPU.
std::optional<GPUDynamicLoaderResponse> 
LLDBServerPluginMockGPU::GetGPUDynamicLoaderLibraryInfos(
    const GPUDynamicLoaderArgs &args) {
  ProcessMockGPU *mock_process = GetGPUProcess();
  if (!mock_process)
    return std::nullopt;
  return mock_process->GetGPUDynamicLoaderLibraryInfos(args);
}

std::optional<GPUActions> LLDBServerPluginMockGPU::SetRequestedSymbols(
    const std::vector<SymbolValue> &symbols) {
  // Ask for "gpu_kernel" once "gpu_shlib_load" arrives, to test GPUActions
  // returned from here.
  for (const SymbolValue &symbol : symbols) {
    if (symbol.name == "gpu_shlib_load") {
      GPUActions actions = GetNewGPUAction();
      actions.symbol_names.push_back("gpu_kernel");
      return actions;
    }
  }
  return std::nullopt;
}
