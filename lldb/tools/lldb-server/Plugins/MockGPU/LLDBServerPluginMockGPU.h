//===-- LLDBServerPluginMockGPU.h -------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TOOLS_LLDB_SERVER_LLDBSERVERPLUGINMOCKGPU_H
#define LLDB_TOOLS_LLDB_SERVER_LLDBSERVERPLUGINMOCKGPU_H

#include "Plugins/Process/gdb-remote/LLDBServerPlugin.h"
#include "lldb/Host/MainLoopBase.h"
#include "lldb/Utility/Status.h"
#include <functional>
#include <mutex>

// This is a mock GPU plugin that is used for testing the LLDBServerPlugin. It
// should be run with the following code as the main binary:
/*

$ cat main.cpp
#include <stdio.h>

struct ShlibInfo {
  const char *path = nullptr;
  ShlibInfo *next = nullptr;
};

ShlibInfo g_shlib_list = { "/tmp/a.out", nullptr};

int gpu_initialize() {
  return puts(__FUNCTION__);
}
int gpu_shlib_load() {
  return puts(__FUNCTION__);
}
int gpu_third_stop() {
  return puts(__FUNCTION__);
}
int gpu_resume_and_wait_for_resume() {
  return puts(__FUNCTION__);
}
int gpu_wait_for_stop() {
  return puts(__FUNCTION__);
}
int main(int argc, const char **argv) {
  gpu_initialize();
  gpu_shlib_load();
  gpu_third_stop();
  gpu_shlib_load();
  gpu_resume_and_wait_for_resume();
  gpu_wait_for_stop();
  gpu_shlib_load();
  return 0; // Break here
}
$ clang++ -g -O0 -o a.out main.cpp
$ ninja lldb lldb-server
$ ./bin/lldb a.out -o 'b /Break here/ -o run

*/
// If the above code is run, you will be stopped at the breakpoint and the Mock
// GPU target will be selected. Try doing a "reg read --all" to see the state
// of the GPU registers. Then you can select the native process target with
// "target select 0" and issue commands to the native process, and then select
// the GPU target with "target select 1" and issue commands to the GPU target.

namespace lldb_private {

class TCPSocket;

namespace lldb_server {

class ProcessMockGPU;

class LLDBServerPluginMockGPU : public LLDBServerPlugin {
public:
  LLDBServerPluginMockGPU(LLDBServerPlugin::GDBServer &native_process,
                          MainLoop &main_loop);
  ~LLDBServerPluginMockGPU() override;
  llvm::StringRef GetPluginName() override;
  int GetEventFileDescriptorAtIndex(size_t idx) override;
  bool HandleEventFileDescriptorEvent(int fd) override;
  GPUActions GetInitializeActions() override;
  std::optional<LLDBSettings> GetLLDBSettings() override;
  std::optional<struct GPUActions> NativeProcessIsStopping() override;
  Status NativeProcessWillResume(lldb::pid_t pid) override;
  void NativeProcessDidExit(const WaitStatus &exit_status) override;
  llvm::Expected<GPUPluginBreakpointHitResponse>
  BreakpointWasHit(GPUPluginBreakpointHitArgs &args) override;
  
  std::optional<GPUDynamicLoaderResponse> 
  GetGPUDynamicLoaderLibraryInfos(const GPUDynamicLoaderArgs &args) override;

  std::optional<GPUActions>
  SetRequestedSymbols(const std::vector<SymbolValue> &symbols) override;

private:
  bool m_refuse_next_resume = false;

  ProcessMockGPU *GetGPUProcess() const;
  std::optional<GPUPluginConnectionInfo> CreateConnection();
  void CloseFDs();
  /// Call \p fn once the process \p get_process returns is running, checking
  /// from the main loop every 100 ms until then, as long as the native
  /// process lives.
  void CallWhenRunning(std::function<NativeProcessProtocol *()> get_process,
                       std::function<void()> fn);

  // Used with a socketpair to get events on the native ptrace event queue.
  int m_fds[2] = {-1, -1};
  Status m_main_loop_status;

  // Connection state tracking
  std::unique_ptr<TCPSocket> m_listen_socket;
  std::vector<MainLoopBase::ReadHandleUP> m_read_handles;
};

} // namespace lldb_server
} // namespace lldb_private

#endif // LLDB_TOOLS_LLDB_SERVER_LLDBSERVERPLUGINMOCKGPU_H
