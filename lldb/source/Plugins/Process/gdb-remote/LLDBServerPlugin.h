//===-- LLDBServerPlugin.h --------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TOOLS_LLDB_SERVER_LLDBSERVERPLUGIN_H
#define LLDB_TOOLS_LLDB_SERVER_LLDBSERVERPLUGIN_H

#include "lldb/Host/MainLoop.h"
#include "lldb/Host/common/NativeProcessProtocol.h"
#include "lldb/Utility/GPUGDBRemotePackets.h"
#include "lldb/lldb-types.h"
#include "llvm/Support/JSON.h"

#include <functional>
#include <mutex>
#include <optional>
#include <stdint.h>
#include <string>

namespace lldb_private {

namespace process_gdb_remote {
class GDBRemoteCommunicationServerLLGS;
} // namespace process_gdb_remote

namespace lldb_server {

class LLDBServerPlugin {
protected:
  // Add a version field to allow the APIs to change over time.
  using GDBServer = process_gdb_remote::GDBRemoteCommunicationServerLLGS;
  using Manager = NativeProcessProtocol::Manager;
  GDBServer &m_native_process;
  MainLoop &m_main_loop;
  std::unique_ptr<Manager> m_process_manager_up;
  std::unique_ptr<GDBServer> m_gdb_server;
  bool m_is_listening = false;
  bool m_is_connected = false;
  uint32_t m_gpu_action_identifier = 0;

public:
  LLDBServerPlugin(GDBServer &native_process, MainLoop &main_loop);
  virtual ~LLDBServerPlugin();

  /// Check if we are already connected.
  bool IsConnected() const { return m_is_connected; }

  /// Whether this plug-in debugs a GPU process for a connected client.
  bool IsDebuggingGPUProcess();

  /// Tell the native process's GDB server that this plug-in no longer debugs a
  /// GPU process for its client.
  void DidStopDebuggingGPUProcess();

  /// Create a new GPUActions with the next unique identifier and plugin name.
  GPUActions GetNewGPUAction() {
    return GPUActions(GetPluginName(), ++m_gpu_action_identifier);
  }

  virtual llvm::StringRef GetPluginName() = 0;

  /// Stop the native process if it is running.
  ///
  /// Some plug-ins might want to stop the native process if it is running,
  /// for example when their GPU stops, or so that the plug-in can return some
  /// GPUActions from NativeProcessIsStopping(). This can be called from any
  /// thread, and returns without waiting: the native process's GDB server
  /// interrupts it on its own main loop, and the client learns of the stop
  /// from the stop reply to its continue, which reports it as a
  /// lldb::eStopReasonTargetSync stop rather than as an interrupt. The stop
  /// reply names this plug-in, so that the client can tell which target the
  /// process stopped for.
  void HaltNativeProcessIfNeeded();

  /// Get notified when the process is stopping.
  ///
  /// This function will get called each time native process stops as the stop
  /// reply packet is being created. If the plug-in is ready to be activated,
  /// return a GPUPluginConnectionInfo with a value connection URL to use with
  /// "process connect" which can connect to this plug-in. Plug-ins should wait
  /// for a connection to be made before trying to do any blocking code. The
  /// plug-in should assume the users do not want to use any features unless a
  /// connection is made.
  virtual std::optional<GPUActions> NativeProcessIsStopping() {
    return std::nullopt;
  };

  /// Get the GPU plug-in notified when the native process exits.
  ///
  /// This function will get called when the native process exits. This allows
  /// GPU plugins to perform proper termination.
  ///
  /// \param[in] exit_status The exit status of the native process.
  virtual void NativeProcessDidExit(const WaitStatus &exit_status) = 0;

  /// Get the GPU plug-in notified when a native process execs, before the exec
  /// stop is reported. Don't report an exit for a GPU process that a client
  /// debugs: the client ends it.
  virtual void NativeProcessDidExec(NativeProcessProtocol &process) {}

  /// Get the GPU plug-in notified before the GDB server detaches from a native
  /// process, such as the parent when lldb follows the child of a fork. Don't
  /// report an exit for a GPU process that a client debugs: the client ends
  /// it.
  virtual void NativeProcessWillDetach(NativeProcessProtocol &process) {}

  /// Get the GPU plug-in notified when lldb disconnects from its GDB server.
  ///
  /// This function will get called on the GDB server's main loop, which keeps
  /// running, because it can be the main loop of the native process's GDB
  /// server. A plug-in that runs a main loop of its own can end it here.
  virtual void ClientDidDisconnect() {}

  /// Get the GPU plug-in initialization actions.
  ///
  /// Each GPU plugin can return a structure that describes the GPU plug-in and
  /// any actions that should be performed right away .Actions include setting
  /// any breakpoints it requires in the native process. GPU plug-ins might want
  /// to set breakpoints in the native process to know when the GPU has been
  /// initialized, or when the GPU has shared libraries that get loaded.
  /// They can do this by populating returning any actions needed when this
  /// function is called.
  ///
  /// The contents of this structure will be converted to JSON and sent to the
  /// LLDB client. The structure allows plug-ins to set breakpoints by name
  /// and to also request symbol values that should be sent when the breakpoint
  /// gets hit. When the breakpoint is hit, the BreakpointWasHit(...) method
  /// will get called with a structure that identifies the plugin,
  /// breakpoint and it will supply any requested symbol values.
  virtual GPUActions GetInitializeActions() = 0;

  /// Get a file descriptor to listen for in the ptrace epoll loop.
  ///
  /// When polling for process ptrace events, plug-ins can supply extra file
  /// descriptors that should be listened to. When a file descriptor has
  /// events, the LLDBServerPlugin::HandleFileDescriptorEvent(...) function
  /// will get called synchronously from the event loop listening for events.
  /// This allows synchronization with the ptrace event loop.
  ///
  /// \param idx The index of the file descriptor to add.
  ///
  /// \return A valid file descriptor if \a idx is a valid index, or -1.
  virtual int GetEventFileDescriptorAtIndex(size_t idx) { return -1; }

  /// Handle a file descriptor event that was registered with the lldb-server
  /// from previous calls to LLDBServerPlugin::GetEventFileDescriptorAtIndex()
  ///
  /// \param fd The file descriptor event to handle.
  virtual bool HandleEventFileDescriptorEvent(int fd) { return false; }

  /// Called when a breakpoint is hit in the native process.
  ///
  /// LLDBServerPlugin objects can set breakpoints in the native process by
  /// calling m_process.SetBreakpoint(...) to help implement funcionality,
  /// such as dynamic library loading in GPUs or to synchronize in any other
  /// way with the native process.
  virtual llvm::Expected<GPUPluginBreakpointHitResponse>
  BreakpointWasHit(GPUPluginBreakpointHitArgs &args) = 0;

  /// Get the GPU dynamic libraries from the GPU plug-in.
  ///
  /// If a GPU plug-in decides to launch a stand alone GDB server binary that
  /// can debug the GPU, it might not have the ability to communicate with the
  /// native process. In this case the plug-in can return LLDBSettings that tell
  /// LLDB to use a different dynamic loader that is built into LLDB, or it can
  /// tell LLDB to send the request to through the CPU GDB remote connection
  /// which can then call this GPU plug-in function. This is done by setting the 
  /// LLDBSettings::send_dyld_packet_to_gpu to false in GetLLDBSettings(). 
  /// Then this function can access the native CPU connection to figure out
  /// what shared libraries are to load/unlooad. This allows flexibility for
  /// GPU plug-ins and how they load the shared libraries.
  virtual std::optional<GPUDynamicLoaderResponse> 
  GetGPUDynamicLoaderLibraryInfos(const GPUDynamicLoaderArgs &args) {
    return std::nullopt;
  }

  /// Get any custom LLDB settings needed to debug this LLDBServerPlugin.
  ///
  /// Clients can currently customize the LLDB dynamic loader plug-in name
  /// if they want to use a custom dynamic loader plug-in, or they can specify
  /// the "gdb-remote-gpu" to use the DynamicLoaderGDBRemoteGPU plug-in in
  /// the LLDB client. Using the DynamicLoaderGDBRemoteGPU will cause it to
  /// call the LLDBServerPlugin::GetGPUDynamicLoaderLibraryInfos() or
  /// NativeProcessProtocol::GetGPUDynamicLoaderLibraryInfos() to fetch shared
  /// libraries. Which one gets call depends on the value of the
  /// LLDBSettings::send_dyld_packet_to_gpu boolean value. If this is set to
  /// true, then NativeProcessProtocol::GetGPUDynamicLoaderLibraryInfos() will
  /// be called. If set to false, then the LLDB server plugin will have its
  /// LLDBServerPlugin::GetGPUDynamicLoaderLibraryInfos() method called. This is
  /// handy when the GPU GDB server isn't able to figure out shared libraries
  /// on its own and requires being able to introspect the native process. 
  virtual std::optional<LLDBSettings> GetLLDBSettings() {
    LLDBSettings settings;
    settings.gpu_plugin_name = GetPluginName();
    settings.dyld_plugin_name = "gdb-remote-gpu";
    settings.send_dyld_packet_to_gpu = true;
    return settings;
  }
  /// Receives the values of symbols that a GPUActions requested. Only symbols
  /// that have resolved are delivered, and each is delivered once. A symbol
  /// whose module is not loaded yet is delivered later, when that module
  /// loads, so this can be called several times for one request.
  ///
  /// Return GPUActions to have lldb act on the symbols, for example to set
  /// breakpoints at them. lldb handles them once it has delivered every
  /// symbol that resolved, so they can request more symbols.
  virtual std::optional<GPUActions>
  SetRequestedSymbols(const std::vector<SymbolValue> &symbols) {
    return std::nullopt;
  }

protected:
  std::mutex m_connect_mutex;
};

} // namespace lldb_server
} // namespace lldb_private

#endif // LLDB_TOOLS_LLDB_SERVER_LLDBSERVERPLUGIN_H
