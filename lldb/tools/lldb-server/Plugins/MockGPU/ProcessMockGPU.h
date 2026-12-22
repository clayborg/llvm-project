//===-- ProcessMockGPU.h ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TOOLS_LLDB_SERVER_PROCESSMOCKGPU_H
#define LLDB_TOOLS_LLDB_SERVER_PROCESSMOCKGPU_H

#include "lldb/Host/common/NativeProcessProtocol.h"
#include "lldb/Utility/ProcessInfo.h"
#include <map>
#include <memory>
#include <optional>
#include <tuple>

namespace lldb_private {
namespace lldb_server {

class ThreadMockGPU;

/// \class ProcessMockGPU
/// Abstract class that extends \a NativeProcessProtocol for a mock GPU. This
/// class is used to unit testing the GPU plugins in lldb-server.
class ProcessMockGPU : public NativeProcessProtocol {
  struct ResumeStop {
    lldb::tid_t tid;
    std::optional<lldb::addr_t> pc_after_step;
  };

  // TODO: change NativeProcessProtocol::GetArchitecture() to return by value
  mutable ArchSpec m_arch;
  ProcessInstanceInfo m_process_info;
  MainLoop &m_main_loop;
  // Guarded by m_state_mutex.
  std::shared_ptr<ResumeStop> m_pending_resume_stop;
  bool m_detach_failed = false;
  /// The bytes written to the address spaces, by address space, thread and
  /// address. The thread is 0 in "Global" memory, which every thread shares.
  std::map<std::tuple<lldb::addr_space_t, lldb::tid_t, lldb::addr_t>, uint8_t>
      m_written_memory;

  /// Get the thread whose memory \a process_addr is in, or 0 for memory that
  /// every thread shares.
  ///
  /// \param[in] process_addr
  ///     An address in an address space other than the default one.
  ///
  /// \param[in] access
  ///     "reading from" or "writing to", for the error message.
  ///
  /// \return
  ///     The thread, or an error for an address space or a thread that the
  ///     process doesn't have, or for "Thread" memory with no thread.
  llvm::Expected<lldb::tid_t>
  GetMemoryThread(const ProcessAddress &process_addr, llvm::StringRef access);

public:

class Manager : public NativeProcessProtocol::Manager {
  public:
    Manager(MainLoop &mainloop)
        : NativeProcessProtocol::Manager(mainloop) {}
  
    llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
    Launch(ProcessLaunchInfo &launch_info,
           NativeProcessProtocol::NativeDelegate &native_delegate) override;
  
    llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
    Attach(lldb::pid_t pid,
           NativeProcessProtocol::NativeDelegate &native_delegate) override;
  
    Extension GetSupportedExtensions() const override;
  };

  ProcessMockGPU(lldb::pid_t pid, NativeDelegate &delegate,
                 MainLoop &main_loop);

  Status Resume(const ResumeActionList &resume_actions) override;

  Status Halt() override;

  Status Detach() override;

  /// Sends a process a UNIX signal \a signal.
  ///
  /// \return
  ///     Returns an error object.
  Status Signal(int signo) override;

  /// Tells a process to interrupt all operations as if by a Ctrl-C.
  ///
  /// The default implementation will send a local host's equivalent of
  /// a SIGSTOP to the process via the NativeProcessProtocol::Signal()
  /// operation.
  ///
  /// \return
  ///     Returns an error object.
  Status Interrupt() override;

  Status Kill() override;

  Status ReadMemory(const ProcessAddress &process_addr, void *buf, size_t size,
                    size_t &bytes_read) override;

  std::vector<AddressSpaceInfo> GetAddressSpaces() override;

  Status WriteMemory(lldb::addr_t addr, const void *buf, size_t size,
                     size_t &bytes_written) override;

  Status WriteMemory(const ProcessAddress &process_addr, const void *buf,
                     size_t size, size_t &bytes_written) override;

  lldb::addr_t GetSharedLibraryInfoAddress() override;

  size_t UpdateThreads() override;

  const ArchSpec &GetArchitecture() const override;

  // Breakpoint functions
  Status SetBreakpoint(lldb::addr_t addr, uint32_t size,
                       bool hardware) override;

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
  GetAuxvData() const override;

  Status GetLoadedModuleFileSpec(const char *module_path,
                                 FileSpec &file_spec) override;

  Status GetFileLoadAddress(const llvm::StringRef &file_name,
                            lldb::addr_t &load_addr) override;

  bool GetProcessInfo(ProcessInstanceInfo &info) override;

  std::optional<GPUDynamicLoaderResponse>
  GetGPUDynamicLoaderLibraryInfos(const GPUDynamicLoaderArgs &args) override;

  std::optional<llvm::json::Value> GetKernelInfos() override;

  // Custom accessors
  void SetLaunchInfo(ProcessLaunchInfo &launch_info);

  /// Called when the native process exits to set the GPU process exit status
  void HandleNativeProcessExit(const WaitStatus &exit_status);

  /// Stop the running GPU as if its current thread stopped for \p reason.
  /// The other threads report no reason, as on a real GPU, where one wave
  /// carries the stop. Does nothing unless the process is running.
  void StopWith(lldb::StopReason reason, uint32_t signo = 0,
                llvm::StringRef description = {});

private:
  /// Make \p thread the current thread and the one that reports \p reason
  /// at the next stop. The other threads report no reason.
  void SetStoppingThread(ThreadMockGPU &thread, lldb::StopReason reason,
                         uint32_t signo = 0, llvm::StringRef description = {});
};


} // namespace lldb_server
} // namespace lldb_private

#endif
