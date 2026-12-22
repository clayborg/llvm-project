//===-- ProcessMockGPU.cpp --------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProcessMockGPU.h"
#include "ThreadMockGPU.h"

#include "Plugins/Process/gdb-remote/ProcessGDBRemoteLog.h"
#include "lldb/Host/Debug.h"
#include "lldb/Host/ProcessLaunchInfo.h"
#include "lldb/Utility/ProcessInfo.h"
#include "lldb/Utility/Status.h"
#include "lldb/Utility/UnimplementedError.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Process.h"
#include <csignal>
#include <mutex>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::lldb_server;
using namespace lldb_private::process_gdb_remote;

ProcessMockGPU::ProcessMockGPU(lldb::pid_t pid, NativeDelegate &delegate,
                               MainLoop &main_loop)
    : NativeProcessProtocol(pid, -1, delegate), m_main_loop(main_loop) {
  m_state = eStateStopped;
  UpdateThreads();
}

void ProcessMockGPU::SetStoppingThread(ThreadMockGPU &thread, StopReason reason,
                                       uint32_t signo,
                                       llvm::StringRef description) {
  for (NativeThreadProtocol &other : Threads())
    static_cast<ThreadMockGPU &>(other).SetStopReason(eStopReasonNone);
  thread.SetStopReason(reason, signo, description);
  SetCurrentThreadID(thread.GetID());
}

Status ProcessMockGPU::Resume(const ResumeActionList &resume_actions) {
  std::lock_guard<std::recursive_mutex> guard(m_state_mutex);

  // Prefer an already active thread, which can stop before anything runs.
  NativeThreadProtocol *activation_thread = nullptr;
  for (const auto &action : resume_actions.GetActions()) {
    if (!action.resume_until_active ||
        resume_actions.GetActionForThread(action.tid, false) != &action)
      continue;
    auto *thread = GetThreadByID(action.tid);
    if (!thread)
      return Status::FromErrorString("unknown mock GPU thread");
    if (thread->GetIsActive()) {
      activation_thread = thread;
      break;
    }
    if (!activation_thread)
      activation_thread = thread;
  }
  if (!activation_thread) {
    SetState(eStateRunning, true);
    return Status();
  }

  ResumeStop stop{activation_thread->GetID(), std::nullopt};
  if (!activation_thread->GetIsActive()) {
    // In the mock, an active thread can step before an inactive one wakes up.
    for (NativeThreadProtocol &thread : Threads()) {
      const auto *action =
          resume_actions.GetActionForThread(thread.GetID(), true);
      if (!action || action->state != eStateStepping || !thread.GetIsActive())
        continue;
      const lldb::addr_t pc = thread.GetRegisterContext().GetPC();
      if (pc == LLDB_INVALID_ADDRESS)
        return Status::FromErrorString("could not read mock GPU thread PC");
      stop = {thread.GetID(), pc + 1};
      break;
    }
  }

  // Deliver the stop after LLGS has handled the resume request. The weak
  // token expires when the process is destroyed on this loop. The state lock
  // serializes completion with Halt from the native process's delayed-stop
  // thread.
  m_pending_resume_stop = std::make_shared<ResumeStop>(stop);
  std::weak_ptr<ResumeStop> pending_resume_stop = m_pending_resume_stop;
  auto complete_resume = [this, pending_resume_stop](MainLoopBase &) {
    auto pending_stop = pending_resume_stop.lock();
    if (!pending_stop)
      return;
    std::lock_guard<std::recursive_mutex> guard(m_state_mutex);
    if (m_pending_resume_stop != pending_stop)
      return;
    m_pending_resume_stop.reset();
    auto *thread =
        static_cast<ThreadMockGPU *>(GetThreadByID(pending_stop->tid));
    if (thread) {
      StopReason reason = eStopReasonTrace;
      uint32_t signo = SIGTRAP;
      if (pending_stop->pc_after_step) {
        if (Status error = thread->GetRegisterContext().SetPC(
                *pending_stop->pc_after_step);
            error.Fail()) {
          Log *log = GetLog(GDBRLog::Plugin);
          LLDB_LOG_ERROR(log, error.ToError(),
                         "could not advance mock GPU thread PC: {0}");
          reason = eStopReasonSignal;
          signo = SIGSTOP;
        }
      } else {
        thread->SetIsActive(true);
      }
      SetStoppingThread(*thread, reason, signo);
    }
    SetState(eStateStopped, true);
  };
  if (!m_main_loop.AddPendingCallback(complete_resume)) {
    m_pending_resume_stop.reset();
    return Status::FromErrorString("could not queue the mock GPU stop");
  }

  SetState(eStateRunning, true);
  return Status();
}

void ProcessMockGPU::StopWith(StopReason reason, uint32_t signo,
                              llvm::StringRef description) {
  std::lock_guard<std::recursive_mutex> guard(m_state_mutex);
  if (GetState() != eStateRunning)
    return;
  auto *thread = static_cast<ThreadMockGPU *>(GetCurrentThread());
  if (!thread)
    thread = static_cast<ThreadMockGPU *>(GetThreadAtIndex(0));
  if (thread)
    SetStoppingThread(*thread, reason, signo, description);
  Halt();
}

Status ProcessMockGPU::Halt() {
  std::lock_guard<std::recursive_mutex> guard(m_state_mutex);
  m_pending_resume_stop.reset();
  SetState(StateType::eStateStopped, true);
  return Status();
}

Status ProcessMockGPU::Detach() {
  std::lock_guard<std::recursive_mutex> guard(m_state_mutex);
  // Lets a test make the first detach fail.
  if (!m_detach_failed &&
      llvm::sys::Process::GetEnv("LLDB_MOCK_GPU_FAIL_DETACH")) {
    m_detach_failed = true;
    return Status::FromErrorString("the mock GPU process does not detach");
  }
  m_pending_resume_stop.reset();
  SetState(StateType::eStateDetached, true);
  return Status();
}

/// Sends a process a UNIX signal \a signal.
///
/// \return
///     Returns an error object.
Status ProcessMockGPU::Signal(int signo) {
  return Status::FromErrorString("unimplemented");
}

/// Tells a process to interrupt all operations as if by a Ctrl-C.
///
/// The default implementation will send a local host's equivalent of
/// a SIGSTOP to the process via the NativeProcessProtocol::Signal()
/// operation.
///
/// \return
///     Returns an error object.
Status ProcessMockGPU::Interrupt() {
  // Report the interrupt as SIGSTOP, as a native process does, so that the
  // client can tell it from a stop of the GPU's own. Interrupting a GPU that
  // has already stopped succeeds and does nothing, deliberately: the client
  // relies on that when its interrupt races a stop.
  StopWith(eStopReasonSignal, SIGSTOP);
  return Status();
}

Status ProcessMockGPU::Kill() { return Status(); }

#define ADDR_SPACE_1 1
#define ADDR_SPACE_2 2

std::vector<AddressSpaceInfo> ProcessMockGPU::GetAddressSpaces() {
  std::vector<AddressSpaceInfo> result;
  // Pointers point into "Global", as generic pointers do on a real GPU.
  result.push_back({"Global", ADDR_SPACE_1, false,
                    /*flat_aperture=*/std::nullopt,
                    /*is_pointee_default=*/true});
  result.push_back({"Thread", ADDR_SPACE_2, true});
  return result;
}

llvm::Expected<lldb::tid_t>
ProcessMockGPU::GetMemoryThread(const ProcessAddress &process_addr,
                                llvm::StringRef access) {
  NativeThreadProtocol *thread = nullptr;
  if (std::optional<lldb::tid_t> tid = process_addr.GetThreadID()) {
    thread = GetThreadByID(*tid);
    if (!thread)
      return llvm::createStringErrorV("invalid thread ID {0:x}", *tid);
  }

  switch (process_addr.GetAddressSpace()) {
  case ADDR_SPACE_1:
    return 0;

  case ADDR_SPACE_2:
    // Address space 2 requires a thread.
    if (thread == nullptr)
      return llvm::createStringErrorV(
          "{0} address space \"Thread\" requires a thread", access);
    return thread->GetID();

  default:
    return llvm::createStringErrorV("invalid address space {0}",
                                    process_addr.GetAddressSpace());
  }
}

Status ProcessMockGPU::ReadMemory(const ProcessAddress &process_addr, void *buf,
                                  size_t size, size_t &bytes_read) {
  if (process_addr.IsInDefaultAddressSpace())
    return Status::FromErrorString("unimplemented");

  bytes_read = 0;
  const lldb::addr_space_t addr_space = process_addr.GetAddressSpace();
  llvm::Expected<lldb::tid_t> thread =
      GetMemoryThread(process_addr, "reading from");
  if (!thread)
    return Status::FromError(thread.takeError());

  // A byte that was never written reads as the number of its address space,
  // in ASCII.
  const uint8_t unwritten = addr_space == ADDR_SPACE_1 ? '1' : '2';
  uint8_t *bytes = static_cast<uint8_t *>(buf);
  for (size_t i = 0; i < size; ++i) {
    auto pos = m_written_memory.find(
        {addr_space, *thread, process_addr.GetValue() + i});
    bytes[i] = pos == m_written_memory.end() ? unwritten : pos->second;
  }
  bytes_read = size;
  return Status();
}

Status ProcessMockGPU::WriteMemory(lldb::addr_t addr, const void *buf,
                                   size_t size, size_t &bytes_written) {
  return Status::FromErrorString("unimplemented");
}

Status ProcessMockGPU::WriteMemory(const ProcessAddress &process_addr,
                                   const void *buf, size_t size,
                                   size_t &bytes_written) {
  if (process_addr.IsInDefaultAddressSpace())
    return WriteMemory(process_addr.GetValue(), buf, size, bytes_written);

  bytes_written = 0;
  const lldb::addr_space_t addr_space = process_addr.GetAddressSpace();
  llvm::Expected<lldb::tid_t> thread =
      GetMemoryThread(process_addr, "writing to");
  if (!thread)
    return Status::FromError(thread.takeError());

  const uint8_t *bytes = static_cast<const uint8_t *>(buf);
  for (size_t i = 0; i < size; ++i)
    m_written_memory[{addr_space, *thread, process_addr.GetValue() + i}] =
        bytes[i];
  bytes_written = size;
  return Status();
}

lldb::addr_t ProcessMockGPU::GetSharedLibraryInfoAddress() {
  return LLDB_INVALID_ADDRESS;
}

size_t ProcessMockGPU::UpdateThreads() {
  if (m_threads.empty()) {
    lldb::tid_t tid = 3456;
    lldb::tid_t lane_id = 0;
    lldb::tid_t simd_id = 1;
    m_threads.push_back(
        std::make_unique<ThreadMockGPU>(*this, tid, lane_id, simd_id));
    // Set the thread to inactive to verify gets sent back to LLDB.
    m_threads.back()->SetIsActive(false);
    SetCurrentThreadID(tid);

    if (llvm::sys::Process::GetEnv("LLDB_MOCK_GPU_MULTI_THREAD")) {
      m_threads.push_back(std::make_unique<ThreadMockGPU>(
          *this, tid + 1, lane_id + 1, simd_id));
      m_threads.back()->SetIsActive(false);
      m_threads.push_back(std::make_unique<ThreadMockGPU>(
          *this, tid + 2, lane_id + 2, simd_id));
    }
  }
  return m_threads.size();
}

const ArchSpec &ProcessMockGPU::GetArchitecture() const {
  m_arch = ArchSpec("mockgpu");
  return m_arch;
}

// Breakpoint functions
Status ProcessMockGPU::SetBreakpoint(lldb::addr_t addr, uint32_t size,
                                     bool hardware) {
  return Status::FromErrorString("unimplemented");
}

llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
ProcessMockGPU::GetAuxvData() const {
  return nullptr; // TODO: try to return
                  // llvm::make_error<UnimplementedError>();
}

Status ProcessMockGPU::GetLoadedModuleFileSpec(const char *module_path,
                                               FileSpec &file_spec) {
  return Status::FromErrorString("unimplemented");
}

Status ProcessMockGPU::GetFileLoadAddress(const llvm::StringRef &file_name,
                                          lldb::addr_t &load_addr) {
  return Status::FromErrorString("unimplemented");
}

void ProcessMockGPU::SetLaunchInfo(ProcessLaunchInfo &launch_info) {
  static_cast<ProcessInfo &>(m_process_info) =
      static_cast<ProcessInfo &>(launch_info);
}

bool ProcessMockGPU::GetProcessInfo(ProcessInstanceInfo &proc_info) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGF(log, "ProcessMockGPU::%s() entered", __FUNCTION__);
  m_process_info.SetProcessID(m_pid);
  m_process_info.SetArchitecture(GetArchitecture());
  proc_info = m_process_info;
  return true;
}

std::optional<GPUDynamicLoaderResponse> 
ProcessMockGPU::GetGPUDynamicLoaderLibraryInfos(const GPUDynamicLoaderArgs &args) {
  GPUDynamicLoaderResponse response;
  // First example of a shared library. This is for cases where there is a file
  // on disk that contains an object file that can be loaded into the process
  // and everything should be slid to the load address. All sections within this
  // file will be loaded at their file address + 0x20000. This is very typical
  // for ELF files.
  GPUDynamicLoaderLibraryInfo lib1;
  lib1.pathname = "/usr/lib/lib1.so";
  lib1.uuid_str = "A5D69E75-92DE-3FAB-BD95-5171EAE860CC";
  lib1.load_address = 0x20000;
  response.library_infos.push_back(lib1);
  // Second example of a shared library. This is for cases where there is an
  // object file contained within another object file at some file offset with
  // a file size. This one is slid to 0x30000, and all sections will get slid
  // by the same amount.
  GPUDynamicLoaderLibraryInfo lib2;
  lib2.pathname = "/tmp/a.out";
  lib1.uuid_str = "9F6F8018-B2D8-3946-8F38-38B0B890CC31";
  lib2.load_address = 0x30000;
  lib2.file_offset = 0x1000;
  lib2.file_size = 0x500;
  response.library_infos.push_back(lib2);
  /// Third example of a shared library. This is for cases where there the 
  /// object file is loaded into the memory of the native process. LLDB will 
  /// need create an in memory object file using the data in this info.
  GPUDynamicLoaderLibraryInfo lib3;
  lib3.pathname = "/usr/lib/lib3.so";
  lib3.native_memory_address = 0x4500000;
  lib3.native_memory_size = 0x2000;
  response.library_infos.push_back(lib3);

  /// Fourth example of a shared library where we load each of the top level
  /// sections of an object file at different addresses. 
  GPUDynamicLoaderLibraryInfo lib4;
  lib4.pathname = "/usr/lib/lib4.so";
  lib4.loaded_sections.push_back({{"PT_LOAD[0]"}, 0x0e0000});
  lib4.loaded_sections.push_back({{"PT_LOAD[1]"}, 0x100000});
  lib4.loaded_sections.push_back({{"PT_LOAD[2]"}, 0x0f0000});
  lib4.loaded_sections.push_back({{"PT_LOAD[3]"}, 0x020000});
  response.library_infos.push_back(lib4);

  /// Fifth example of a shared library. This is for cases where there the 
  /// object file is loaded individual sections are loaded at different 
  /// addresses instead of having a single load address for the entire object 
  /// file. This allows GPU plug-ins to load sections at different addresses 
  /// as they are loaded by the GPU driver. Sections can be created for 
  /// functions in the ObjectFileELF plug-in when parsing the GPU ELF file so
  /// that individual functions can be loaded at different addresses as the 
  /// driver loads them.
  GPUDynamicLoaderLibraryInfo lib5;
  lib5.pathname = "/usr/lib/lib5.so";
  /// Here we are going to assume that the .text section has functions that 
  /// create sections for each function in the object file. Then each function 
  /// can be loaded at a different address as the driver loads them.
  lib5.loaded_sections.push_back({{"PT_LOAD[1]", ".text", "foo"}, 0x80000}); 
  lib5.loaded_sections.push_back({{"PT_LOAD[1]", ".text", "bar"}, 0x80200}); 
  response.library_infos.push_back(lib5);
  return response;
}

std::optional<llvm::json::Value> ProcessMockGPU::GetKernelInfos() {
  // Three mock kernels, each launched with a different set of arguments. What
  // ends up in the "args" dictionary of a kernel is entirely up to the GPU
  // plug-in; the "summary-format" and "info-format" strings below are what
  // tell LLDB how to present those arguments to the user.
  llvm::json::Array kernel_infos{
      llvm::json::Object{
          {"name", "vector_add"},
          {"id", 1},
          {"args",
           llvm::json::Object{
               {"grid_size", llvm::json::Array{1024, 1, 1}},
               {"work_group_size", llvm::json::Array{64, 1, 1}},
               {"lhs", 0x100000},
               {"rhs", 0x200000},
               {"result", 0x300000},
               {"count", 1024},
           }},
      },
      llvm::json::Object{
          {"name", "matrix_multiply"},
          {"id", 2},
          {"args",
           llvm::json::Object{
               {"grid_size", llvm::json::Array{64, 64, 1}},
               {"work_group_size", llvm::json::Array{16, 16, 1}},
               {"a", 0x400000},
               {"b", 0x500000},
               {"c", 0x600000},
               {"m", 64},
               {"n", 64},
               {"k", 64},
           }},
      },
      llvm::json::Object{
          {"name", "reduce_sum"},
          {"id", 3},
          {"args",
           llvm::json::Object{
               {"grid_size", llvm::json::Array{512, 1, 1}},
               {"work_group_size", llvm::json::Array{128, 1, 1}},
               {"input", 0x700000},
               {"output", 0x800000},
               {"count", 65536},
               {"scale", 0.5},
           }},
      },
  };

  llvm::json::Object kernels{
      {"kernel_infos", std::move(kernel_infos)},
      // One line per kernel, used when listing all of the kernels. The values
      // are pulled out of an entry in the "kernel_infos" array above using the
      // "${kernel.info.<dot.separated.path>}" format entities.
      {"summary-format", "${kernel.info.name} (id = ${kernel.info.id}) "
                         "grid = ${kernel.info.args.grid_size} "
                         "work group = ${kernel.info.args.work_group_size}"},
      // The full details for a single kernel.
      {"info-format", "kernel ${kernel.info.name}:\n"
                      "  id               = ${kernel.info.id}\n"
                      "  grid size        = ${kernel.info.args.grid_size}\n"
                      "  work group size  = "
                      "${kernel.info.args.work_group_size}\n"
                      "  arguments        = ${kernel.info.args}\n"},
  };
  return llvm::json::Value(std::move(kernels));
}

llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
ProcessMockGPU::Manager::Launch(
    ProcessLaunchInfo &launch_info,
    NativeProcessProtocol::NativeDelegate &native_delegate) {
  lldb::pid_t pid = 1234;
  auto proc_up =
      std::make_unique<ProcessMockGPU>(pid, native_delegate, m_mainloop);
  proc_up->SetLaunchInfo(launch_info);
  return proc_up;
}

llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
ProcessMockGPU::Manager::Attach(
    lldb::pid_t pid, NativeProcessProtocol::NativeDelegate &native_delegate) {
  return llvm::createStringError("Unimplemented function");
}


ProcessMockGPU::Extension
ProcessMockGPU::Manager::GetSupportedExtensions() const {
  return Extension::lldb_settings | Extension::address_spaces |
         Extension::resume_until_active;
}

void ProcessMockGPU::HandleNativeProcessExit(const WaitStatus &exit_status) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "ProcessMockGPU::{0}() native process exited with status=({1})",
           __FUNCTION__, exit_status);

  // Lets a test keep this process after the native process exits, for its
  // client to end.
  if (llvm::sys::Process::GetEnv("LLDB_MOCK_GPU_OUTLIVE_NATIVE_PROCESS"))
    return;

  // Set our exit status to match the native process and notify delegates.
  std::lock_guard<std::recursive_mutex> guard(m_state_mutex);
  m_pending_resume_stop.reset();
  SetExitStatus(exit_status, true);
}
