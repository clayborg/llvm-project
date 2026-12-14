//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProcessNVGPU.h"
#include "../Utils/Utils.h"
#include "AddressSpaces.h"
#include "Plugins/Process/gdb-remote/ProcessGDBRemoteLog.h"
#include "ThreadNVGPU.h"
#include "cudadebugger.h"
#include "lldb/Host/ProcessLaunchInfo.h"
#include "lldb/Target/UnixSignals.h"
#include "lldb/Utility/DataBufferLLVM.h"
#include "lldb/Utility/NVGPU/CubinSections.h"
#include "lldb/Utility/ProcessInfo.h"
#include "lldb/Utility/State.h"
#include "lldb/Utility/Status.h"
#include "lldb/lldb-enumerations.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Object/ELF.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Support/Base64.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include <optional>
#include <utility>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::lldb_server;
using namespace lldb_private::process_gdb_remote;

ProcessNVGPU::ProcessNVGPU(lldb::pid_t pid, NativeDelegate &delegate)
    : NativeProcessProtocol(pid, -1, delegate), m_arch(GetNVPTXArchitecture()),
      m_api(nullptr), m_fallback_thread(*this,
                                        /*thread_state=*/nullptr, /*tid=*/1) {
  // A tid like -1 would be better, but that would make the first real thread to
  // have a thread id of #2 in the client because the fallback thread would have
  // a different internal id. Therefore, we keep tid=1 for the first HW thread
  // and the fallback thread to avoid confusions when debugging small kernels.

  // We need to initialize the state to stopped so that the client can connect
  // to the server. The gdb-remote protocol refuses to connect to running
  // targets.
  m_state = eStateStopped;

  // As part of connecting the client with the server, we need to set the
  // initial state to stopped, which requires sending some thread to the client.
  // Because of that, we create a fake thread with stopped state.
  m_fallback_thread.SetStoppedByInitialization();
  m_threads.push_back(
      std::unique_ptr<NativeThreadProtocol>(&m_fallback_thread));
  SetCurrentThreadID(m_fallback_thread.GetID());
}

Status ProcessNVGPU::Resume(const ResumeActionList &resume_actions) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "NVGPU::Resume(). Pre-resume state: {}",
           StateToString(GetState()));

  m_held_tids.clear();

  // Find the warp to step while the threads still have this stop's state. The
  // devices run during a dyld stop, so they cannot step.
  std::optional<WarpStep> step;
  if (!m_is_faking_a_stop_for_dyld)
    step = SelectWarpStep(resume_actions);

  // Make stop-derived device state unavailable before GPU execution resumes.
  for (ThreadNVGPU &thread : GPUThreads())
    thread.SetRunning();

  SetState(StateType::eStateRunning, true);

  llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
  if (!api) {
    // The client takes a failed resume for a lost connection and drops the GPU
    // process. Stop again for the same reason instead, once the server has
    // finished handling the resume request.
    std::string reason = llvm::toString(api.takeError());
    LLDB_LOG(log, "NVGPU::Resume(). Stopping again: {0}", reason);
    QueueDeferredStop({DeferredStop::Reason::Fallback, std::move(reason)});
    return Status();
  }

  if (m_is_faking_a_stop_for_dyld) {
    m_is_faking_a_stop_for_dyld = false;
    // The devices go on running, except while a step is pending: then only
    // its warp runs, and the step's stop reports the threads that ran with it.
    if (!m_pending_step)
      RecordHeldThreads(resume_actions);
    // Ack'ing here is fine because the next call to OnDebuggerAPIEvent will
    // be triggered after the Resume packet has been fully processed.
    CUDBGResult res = api->acknowledgeSyncEvents();
    if (res != CUDBG_SUCCESS) {
      QueueDebuggerAPIFault(
          llvm::formatv("Failed to acknowledge CUDA Debugger API events. {0}",
                        cudbgGetErrorString(res))
              .str());
      return Status();
    }
  } else if (step && GetAPIVersion().AtLeast(13, 2, 171)) {
    StepWarp(*api, std::move(*step));
  } else {
    if (step) {
      // API 13.2.170 added the step that does not wait. A step can leave
      // warps at the driver's own stepping breakpoints, and only the
      // breakpoint handles of 13.2.171 tell those from a program's traps.
      // Continue instead: a stop with the warp where it was would not end the
      // client's step, and the client would ask for the step again on every
      // later resume.
      LLDB_LOG(log, "NVGPU::Resume(). Stepping a warp needs CUDA Debugger API "
                    "13.2.171 or newer, so the devices continue instead");
    }
    RecordHeldThreads(resume_actions);
    if (llvm::Error err = ResumeDevices(*api)) {
      QueueDebuggerAPIFault(llvm::toString(std::move(err)));
      return Status();
    }
  }

  // The events that arrived while the GPU process was stopped wait in the
  // queue, and the driver only notifies for newly enqueued events.
  if (m_sync_event_drain_notifier)
    m_sync_event_drain_notifier();
  return Status();
}

llvm::Error ProcessNVGPU::ResumeDevices(const CUDBGAPI_st &api) {
  // Resuming the devices one at a time can miss events, but drivers older than
  // CUDA 13.2 have no call that resumes them all.
  if (GetAPIVersion().AtLeast(13, 2, 0)) {
    CUDBGResult res = api.resumeAllDevices();
    if (res != CUDBG_SUCCESS && res != CUDBG_ERROR_RUNNING_DEVICE)
      return createStringErrorFmt("Failed to resume the CUDA devices. {0}",
                                  cudbgGetErrorString(res));
    return llvm::Error::success();
  }

  for (DeviceState &device : m_devices.GetDevices()) {
    CUDBGResult res = api.resumeDevice(device.GetDeviceId());
    if (res != CUDBG_SUCCESS && res != CUDBG_ERROR_RUNNING_DEVICE)
      return createStringErrorFmt("Failed to resume device {0}. {1}",
                                  device.GetDeviceId(),
                                  cudbgGetErrorString(res));
  }
  return llvm::Error::success();
}

void ProcessNVGPU::RecordHeldThreads(const ResumeActionList &resume_actions) {
  for (ThreadNVGPU &thread : GPUThreads()) {
    const ResumeAction *action =
        resume_actions.GetActionForThread(thread.GetID(), /*default_ok=*/true);
    if (!action || !StateIsRunningState(action->state))
      m_held_tids.insert(thread.GetID());
  }
}

std::optional<ProcessNVGPU::WarpStep>
ProcessNVGPU::SelectWarpStep(const ResumeActionList &resume_actions) {
  std::optional<WarpStep> step;
  for (ThreadNVGPU &thread : GPUThreads()) {
    const ResumeAction *action =
        resume_actions.GetActionForThread(thread.GetID(), /*default_ok=*/true);
    const ThreadState *thread_state = thread.GetThreadState();
    if (!action || action->state != eStateStepping || !thread_state)
      continue;
    const nvgpu::PhysicalCoords &coords = thread_state->GetPhysicalCoords();
    if (!coords.device || !coords.sm || !coords.warp)
      continue;
    if (!step)
      step = WarpStep{*coords.device, *coords.sm, *coords.warp, {}, {}};
    if (step->Contains(coords))
      step->tids.push_back(thread.GetID());
  }
  return step;
}

std::optional<addr_t>
ProcessNVGPU::GetTargetPCForInactiveLane(const CUDBGAPI_st &api,
                                         WarpStep &step) {
  if (step.tids.size() != 1 || !step.can_run_to_pc || step.warp >= 64)
    return std::nullopt;

  auto *thread = static_cast<ThreadNVGPU *>(GetThreadByID(step.tids.front()));
  const ThreadState *lane = thread ? thread->GetThreadState() : nullptr;
  if (!lane || lane->IsActive() != false)
    return std::nullopt;

  // A sibling can hit the temporary breakpoint first, or the warp can stop
  // short of it at a barrier. Make progress with native steps after that.
  step.can_run_to_pc = false;
  const auto index = lane->GetPhysicalCoords().lane;
  CUDBGCbuWarpState cbu{};
  if (index &&
      api.getCbuWarpState(step.device, step.sm, uint64_t{1} << step.warp, &cbu,
                          1) == CUDBG_SUCCESS) {
    // Lanes waiting at BSYNC or WARPSYNC save the synchronization instruction's
    // own PC. A WARPSYNC.COLLECTIVE can even release from another PC.
    LLDB_LOG(GetLog(GDBRLog::Plugin),
             "Inactive lane {0}, PC {1:x}, CBU state {2}", *index,
             lane->GetPC(), static_cast<unsigned>(cbu.threadState[*index]));
    if (cbu.threadState[*index] == CUDBG_CBU_THREAD_STATE_READY)
      return lane->GetPC();
  }
  return std::nullopt;
}

void ProcessNVGPU::StepWarp(const CUDBGAPI_st &api, WarpStep step) {
  CUDBGResult res = CUDBG_ERROR_WARP_RESUME_NOT_POSSIBLE;
  if (auto pc = GetTargetPCForInactiveLane(api, step)) {
    res = api.resumeWarpsUntilPC(step.device, step.sm, uint64_t{1} << step.warp,
                                 *pc, CUDBG_SINGLE_STEP_FLAGS_NON_BLOCKING);
    LLDB_LOG(GetLog(GDBRLog::Plugin),
             "Run warp {0} of SM {1} on device {2} to {3:x}: {4}", step.warp,
             step.sm, step.device, *pc, cudbgGetErrorString(res));
  }
  if (res == CUDBG_ERROR_WARP_RESUME_NOT_POSSIBLE ||
      res == CUDBG_ERROR_NOT_SUPPORTED) {
    // Preserve precise exceptions while the other lanes advance to a barrier.
    uint64_t stepped_warps = 0;
    res = api.singleStepWarp(
        step.device, step.sm, step.warp, /*laneHint=*/~0U, /*nsteps=*/1,
        CUDBG_SINGLE_STEP_FLAGS_NON_BLOCKING |
            CUDBG_SINGLE_STEP_FLAGS_NO_STEP_OVER_WARP_BARRIERS,
        &stepped_warps);
    LLDB_LOG(GetLog(GDBRLog::Plugin),
             "NVGPU::StepWarp(). Device {0}, SM {1}, warp {2}: {3}",
             step.device, step.sm, step.warp, cudbgGetErrorString(res));
  }
  if (res != CUDBG_SUCCESS) {
    QueueDeferredStop(
        {DeferredStop::Reason::Fallback,
         llvm::formatv("Failed to step warp {0} of SM {1} on device {2}. {3}",
                       step.warp, step.sm, step.device,
                       cudbgGetErrorString(res))
             .str()});
    return;
  }
  m_pending_step = std::move(step);
}

void ProcessNVGPU::QueueDebuggerAPIFault(std::string description) {
  LLDB_LOG(GetLog(GDBRLog::Plugin), "NVGPU::QueueDebuggerAPIFault(). {0}",
           description);
  // The event drain can run before the stop is reported, so stop using the API
  // now.
  ClearDebuggerAPI();
  m_api_fault = description;
  QueueDeferredStop({DeferredStop::Reason::APIFault, std::move(description)});
}

void ProcessNVGPU::ClearDebuggerAPI() {
  m_loaded_cubins.clear();
  m_breakpoint_addresses.clear();
  m_deferred_stop.reset();
  m_pending_step.reset();
  m_api = nullptr;
}

void ProcessNVGPU::QueueDeferredStop(DeferredStop stop) {
  m_deferred_stop = std::move(stop);
  if (m_deferred_stop_notifier)
    m_deferred_stop_notifier();
}

bool ProcessNVGPU::HandleDeferredStop() {
  if (!m_deferred_stop || !StateIsRunningState(GetState()))
    return false;
  DeferredStop stop = std::move(*m_deferred_stop);
  m_deferred_stop.reset();
  switch (stop.reason) {
  case DeferredStop::Reason::APIFault:
    if (m_api_fault_handler) {
      m_api_fault_handler(std::move(stop.description));
      break;
    }
    [[fallthrough]];
  case DeferredStop::Reason::Fallback:
    ReportFallbackStop(stop.description);
    break;
  }
  return true;
}

llvm::Error ProcessNVGPU::SetDebuggerAPI(CUDADebuggerAPI &api) {
  Log *log = GetLog(GDBRLog::Plugin);
  m_api = api.GetRawAPI();
  m_api_version = api.GetAPIVersion();
  llvm::Expected<DeviceStateRegistry> devices =
      DeviceStateRegistry::Create(*this);
  if (!devices)
    return devices.takeError();
  m_devices = std::move(*devices);
  size_t max_num_threads = m_devices.GetMaxNumSupportedThreads();
  LLDB_LOG(log,
           "NVGPU::SetDebuggerAPI(). Reserving space for max num threads: {}",
           max_num_threads);
  m_threads.reserve(max_num_threads);
  return llvm::Error::success();
}

Status ProcessNVGPU::Halt() {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "NVGPU::Halt(). Pre-stop state: {0}",
           StateToString(GetState()));

  // A held thread that this stop no longer publishes, as one whose warp has
  // exited, is gone from the client's thread list too.
  for (ThreadNVGPU &thread : GPUThreads()) {
    if (StateIsRunningState(thread.GetState()))
      thread.SetStopped();
    if (m_held_tids.contains(thread.GetID()))
      thread.SetImplicitlyResumed(true);
  }
  m_held_tids.clear();

  SetState(StateType::eStateStopped, true);
  return Status();
}

bool ProcessNVGPU::IsDeviceStateCurrent() const {
  std::lock_guard<std::recursive_mutex> guard(m_state_mutex);
  return m_state == eStateStopped && !m_is_faking_a_stop_for_dyld &&
         m_devices.HasSnapshotForStopID(m_stop_id);
}

Status ProcessNVGPU::Detach() {
  ClearDebuggerAPI();
  SetState(StateType::eStateDetached, true);
  return Status();
}

Status ProcessNVGPU::Signal(int signo) {
  return Status::FromErrorString("unimplemented");
}

Status ProcessNVGPU::Interrupt() {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "NVGPU::Interrupt(). Pre-interrupt state: {0}",
           StateToString(GetState()));

  // The interrupt crossed the stop that answers it.
  if (!StateIsRunningState(GetState()))
    return Status();

  llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
  if (!api) {
    // Without the API, the GPU runs only until the stop that the last resume
    // queued when it found no API or failed. That stop answers the interrupt.
    LLDB_LOG_ERROR(log, api.takeError(), "NVGPU::Interrupt(). {0}");
    return Status();
  }

  if (!GetAPIVersion().AtLeast(13, 2, 0)) {
    LLDB_LOG(log, "NVGPU::Interrupt(). Suspending the devices without waiting "
                  "needs a CUDA 13.2 or newer driver");
    return Status();
  }

  CUDBGResult res = api->suspendAllDevices(/*nonBlocking=*/1);
  if (res == CUDBG_SUCCESS) {
    m_interrupt_state = InterruptState::Waiting;
    return Status();
  }
  // Something suspended the devices first, and its event answers the
  // interrupt: a breakpoint's or an exception's, or the suspension that an
  // earlier interrupt requested, whose event has not arrived yet.
  if (res == CUDBG_ERROR_SUSPENDED_DEVICE) {
    if (m_interrupt_state == InterruptState::StaleSuspension)
      m_interrupt_state = InterruptState::Waiting;
    return Status();
  }
  QueueDebuggerAPIFault(llvm::formatv("Failed to suspend the CUDA devices. {0}",
                                      cudbgGetErrorString(res))
                            .str());
  return Status();
}

llvm::Error ProcessNVGPU::StopAfterAttach() {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "Stopping the GPU now that the attach has finished");

  llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
  if (!api)
    return api.takeError();

  if (!GetAPIVersion().AtLeast(13, 2, 0)) {
    LLDB_LOG(log, "Suspending the devices without waiting needs a CUDA 13.2 or "
                  "newer driver, so the GPU goes on running");
    return llvm::Error::success();
  }

  CUDBGResult res = api->suspendAllDevices(/*nonBlocking=*/1);
  // Something suspended the devices first, such as a breakpoint, and the event
  // for that suspension reports the stop instead.
  if (res != CUDBG_SUCCESS && res != CUDBG_ERROR_SUSPENDED_DEVICE)
    return createStringErrorFmt("Failed to suspend the CUDA devices. {0}",
                                cudbgGetErrorString(res));
  m_attach_stop_pending = true;
  return llvm::Error::success();
}

Status ProcessNVGPU::Kill() { return Status(); }

Status ProcessNVGPU::WriteMemory(lldb::addr_t addr, const void *buf,
                                 size_t size, size_t &bytes_written) {
  return WriteMemory(ProcessAddress(addr), buf, size, bytes_written);
}

lldb::addr_t ProcessNVGPU::GetSharedLibraryInfoAddress() {
  return LLDB_INVALID_ADDRESS;
}

size_t ProcessNVGPU::UpdateThreads() {
  // The NVGPU threads are always up to date with
  // respect to thread state and they keep the thread list populated properly.
  // All this method needs to do is return the thread count.
  return m_threads.size();
}

const ArchSpec &ProcessNVGPU::GetArchitecture() const { return m_arch; }

ArchSpec ProcessNVGPU::GetNVPTXArchitecture() {
  return ArchSpec(eArchTypeELF, llvm::ELF::EM_CUDA,
                  ArchSpec::eNVPTXSubType_nvptx64);
}

Status ProcessNVGPU::SetBreakpoint(lldb::addr_t addr, uint32_t size,
                                   bool hardware) {
  using KeyInfo = llvm::DenseMapInfo<lldb::addr_t>;
  if (addr == KeyInfo::getEmptyKey() || addr == KeyInfo::getTombstoneKey())
    return Status::FromErrorStringWithFormatv(
        "Invalid breakpoint address {0:x}", addr);
  llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
  if (!api)
    return Status::FromError(api.takeError());

  bool installed = false;
  for (DeviceState &device : m_devices.GetDevices()) {
    const uint32_t device_id = device.GetDeviceId();
    m_breakpoint_addresses.erase({device_id, addr});
    // The legacy setBreakpoint can return success for an address outside
    // device code. Check that the device has an instruction here first.
    uint64_t breakpoint_pc;
    CUDBGResult res = api->getAdjustedCodeAddress(
        device_id, addr, &breakpoint_pc, CUDBG_ADJ_CURRENT_ADDRESS);
    if (res == CUDBG_SUCCESS)
      res = api->setBreakpoint(device_id, addr);
    if (res != CUDBG_SUCCESS) {
      LLDB_LOG(GetLog(GDBRLog::Plugin),
               "NVGPU::SetBreakpoint(). Failed to set breakpoint on device "
               "{}: {}",
               device_id, cudbgGetErrorString(res));
      continue;
    }

    installed = true;
    // Only a breakpoint at the requested PC can deliver the expected stop.
    if (breakpoint_pc == addr)
      m_breakpoint_addresses.insert({device_id, addr});
  }

  if (!installed)
    return Status::FromErrorStringWithFormatv(
        "Could not set breakpoint at {0:x} on any CUDA device", addr);
  return Status();
}

Status ProcessNVGPU::RemoveBreakpoint(lldb::addr_t addr, bool hardware) {
  using KeyInfo = llvm::DenseMapInfo<lldb::addr_t>;
  if (addr == KeyInfo::getEmptyKey() || addr == KeyInfo::getTombstoneKey())
    return Status::FromErrorStringWithFormatv(
        "Invalid breakpoint address {0:x}", addr);
  llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
  if (!api)
    return Status::FromError(api.takeError());

  // unsetBreakpoint doesn't return coherent errors, so we just ignore them.
  for (DeviceState &device : m_devices.GetDevices()) {
    CUDBGResult res = api->unsetBreakpoint(device.GetDeviceId(), addr);
    if (res != CUDBG_SUCCESS) {
      LLDB_LOG(
          GetLog(GDBRLog::Plugin),
          "NVGPU::RemoveBreakpoint(). Failed to unset breakpoint on device "
          "{}: {}",
          device.GetDeviceId(), cudbgGetErrorString(res));
    }
    m_breakpoint_addresses.erase({device.GetDeviceId(), addr});
  }

  return Status();
}

llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
ProcessNVGPU::GetAuxvData() const {
  return nullptr;
}

Status ProcessNVGPU::GetLoadedModuleFileSpec(const char *module_path,
                                             FileSpec &file_spec) {
  return Status::FromErrorString("unimplemented");
}

Status ProcessNVGPU::GetFileLoadAddress(const llvm::StringRef &file_name,
                                        lldb::addr_t &load_addr) {
  return Status::FromErrorString("unimplemented");
}

void ProcessNVGPU::SetLaunchInfo(ProcessLaunchInfo &launch_info) {
  static_cast<ProcessInfo &>(m_process_info) =
      static_cast<ProcessInfo &>(launch_info);
}

bool ProcessNVGPU::GetProcessInfo(ProcessInstanceInfo &proc_info) {
  m_process_info.SetProcessID(m_pid);
  m_process_info.SetArchitecture(GetArchitecture());
  proc_info = m_process_info;
  return true;
}

llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
ProcessNVGPU::Manager::Launch(
    ProcessLaunchInfo &launch_info,
    NativeProcessProtocol::NativeDelegate &native_delegate) {
  lldb::pid_t pid = 1;
  auto gpu_up = std::make_unique<ProcessNVGPU>(pid, native_delegate);
  gpu_up->SetDeferredStopNotifier(m_deferred_stop_notifier);
  gpu_up->SetLaunchInfo(launch_info);
  return gpu_up;
}

llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
ProcessNVGPU::Manager::Attach(
    lldb::pid_t pid, NativeProcessProtocol::NativeDelegate &native_delegate) {
  return llvm::createStringError("Unimplemented function");
}

/// Parse ELF sections from a cubin and extract load address information.
///
/// Analyzes the ELF structure of a CUDA binary (cubin) to extract information
/// about loaded sections, including their virtual addresses and names. Only
/// the sections that nvgpu::IsLoadedCubinSection accepts are included in the
/// result.
///
/// \param[in] elf
///     The parsed cubin.
///
/// \param[out] code
///     The relocated executable ranges used to identify breakpoint owners.
///
/// \return
///     Vector of GPUSectionInfo structures containing section details, or an
///     error if the section headers do not parse.
static llvm::Expected<std::vector<GPUSectionInfo>>
GetLoadSectionsForCubin(const llvm::object::ELF64LEObjectFile &elf,
                        llvm::AddressRanges &code) {
  Log *log = GetLog(GDBRLog::Plugin);
  std::vector<GPUSectionInfo> loaded_sections;

  const llvm::object::ELF64LEFile &elf_file = elf.getELFFile();
  llvm::Expected<llvm::object::ELF64LEFile::Elf_Shdr_Range> sections_or_err =
      elf_file.sections();
  if (!sections_or_err)
    return sections_or_err.takeError();

  LLDB_LOGV(log, "GetLoadSectionsForCubin(). Iterating through ELF sections");

  for (const llvm::object::ELF64LEFile::Elf_Shdr &section : *sections_or_err) {
    llvm::Expected<llvm::StringRef> name_or_err =
        elf_file.getSectionName(section);

    if (!name_or_err) {
      LLDB_LOG_ERRORV(
          log, name_or_err.takeError(),
          "GetLoadSectionsForCubin(). Failed to get section name: {0}");
      continue;
    }

    if (!nvgpu::IsLoadedCubinSection(section.sh_flags, section.sh_addr))
      continue;

    // For NVIDIA cubin images, section virtual addresses are encoded as
    // absolute addresses
    LLDB_LOGV(log, "  Section: {0}, Virtual Address: {1:x}, Size: {2}",
              *name_or_err, section.sh_addr, section.sh_size);

    if ((section.sh_flags & llvm::ELF::SHF_EXECINSTR) &&
        section.sh_size <= UINT64_MAX - section.sh_addr)
      code.insert({section.sh_addr, section.sh_addr + section.sh_size});

    // Add the section to the loaded sections list
    GPUSectionInfo section_info;
    section_info.names.push_back(name_or_err->str());
    section_info.load_address = section.sh_addr;
    loaded_sections.push_back(section_info);
  }

  return loaded_sections;
}

llvm::Error ProcessNVGPU::OnElfImageLoaded(
    const CUDBGEvent::cases_st::elfImageLoaded_st &event) {
  const auto &[dev_id, context_id, module_id, elf_image_size, handle,
               properties] = event;

  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGV(log,
            "LLDBServerPluginNVGPU::OnElfImageLoaded() dev_id: {}, context_id: "
            "{}, module_id: {}, elf_image_size: {}, handle: {}, properties: {}",
            dev_id, context_id, module_id, elf_image_size, handle, properties);

  // Only the event drain calls this, and the drain never runs without the API.
  llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
  if (!api)
    return api.takeError();

  // Obtain the elf image
  std::unique_ptr<llvm::WritableMemoryBuffer> data_buffer =
      llvm::WritableMemoryBuffer::getNewUninitMemBuffer(elf_image_size);
  CUDBGResult res = api->getElfImageByHandle(
      dev_id, handle, CUDBGElfImageType::CUDBG_ELF_IMAGE_TYPE_RELOCATED,
      data_buffer->getBufferStart(), elf_image_size);
  if (res != CUDBG_SUCCESS)
    return createStringErrorFmt(
        "Failed to get the ELF image of CUDA module {0:x}. {1}", handle,
        cudbgGetErrorString(res));

  // A cubin that does not parse has no name or section load addresses to
  // report. Skip it rather than stop debugging the GPU.
  llvm::MemoryBufferRef elf_buffer_ref(*data_buffer);
  llvm::Expected<llvm::object::ELF64LEObjectFile> elf_or_err =
      llvm::object::ELF64LEObjectFile::create(elf_buffer_ref);
  if (!elf_or_err) {
    LLDB_LOG_ERROR(log, elf_or_err.takeError(),
                   "NVGPU::OnElfImageLoaded(). Skipping the ELF image of CUDA "
                   "module {1:x}, which does not parse: {0}",
                   handle);
    return llvm::Error::success();
  }
  // Images from the same CUDA module can have distinct handles.
  LoadedCubin cubin{dev_id, context_id, handle, /*code=*/{},
                    /*unique_name=*/{}};
  llvm::Expected<std::vector<GPUSectionInfo>> loaded_sections =
      GetLoadSectionsForCubin(*elf_or_err, cubin.code);
  if (!loaded_sections) {
    LLDB_LOG_ERROR(log, loaded_sections.takeError(),
                   "NVGPU::OnElfImageLoaded(). Skipping the ELF image of CUDA "
                   "module {1:x}, whose sections do not parse: {0}",
                   handle);
    return llvm::Error::success();
  }

  // The client finds a cubin's module by this name, both to load it and to
  // unload it, so a name is never given out twice.
  GPUDynamicLoaderLibraryInfo lib1;
  lib1.pathname = m_cubin_names.GetUniqueName(
      nvgpu::GetCubinBaseName(*elf_or_err, log)
          .value_or("cuda_elf_" + std::to_string(handle)));
  LLDB_LOG(log, "NVGPU::OnElfImageLoaded(). Elf image {0:x} is {1}", handle,
           lib1.pathname);
  lib1.load = true;
  lib1.elf_image_base64_sp = std::make_shared<std::string>(
      llvm::encodeBase64(elf_buffer_ref.getBuffer()));
  lib1.loaded_sections = std::move(*loaded_sections);

  cubin.unique_name = lib1.pathname;
  m_loaded_cubins.push_back(std::move(cubin));
  m_unreported_libraries.push_back(lib1);
  m_all_libraries.push_back(lib1);
  return llvm::Error::success();
}

void ProcessNVGPU::OnCodeUnloaded(uint32_t device, uint64_t context,
                                  std::optional<uint64_t> image_handle) {
  auto unloading = [&](const LoadedCubin &cubin) {
    return cubin.device == device && cubin.context == context &&
           (!image_handle || cubin.handle == *image_handle);
  };
  // The legacy API identifies sites only by device and PC. Keep a site only
  // if its code still belongs to a live image. A raw address in an unparsed
  // cubin has no known owner, so it loses confirmation on unload too.
  for (auto site : llvm::make_early_inc_range(m_breakpoint_addresses)) {
    if (site.first != device)
      continue;
    bool survives = false;
    for (const LoadedCubin &cubin : m_loaded_cubins) {
      if (cubin.device != device || !cubin.code.contains(site.second))
        continue;
      survives = !unloading(cubin);
      if (!survives)
        break;
    }
    if (!survives)
      m_breakpoint_addresses.erase(site);
  }

  Log *log = GetLog(GDBRLog::Plugin);
  for (const LoadedCubin &cubin : m_loaded_cubins) {
    if (!unloading(cubin))
      continue;
    LLDB_LOG(log, "NVGPU::OnCodeUnloaded(). Elf image {0:x} was {1}",
             cubin.handle, cubin.unique_name);
    llvm::erase_if(m_all_libraries,
                   [&cubin](const GPUDynamicLoaderLibraryInfo &library) {
                     return library.pathname == cubin.unique_name;
                   });
    // The client finds the module to unload by its name alone.
    GPUDynamicLoaderLibraryInfo &unloaded =
        m_unreported_libraries.emplace_back();
    unloaded.pathname = cubin.unique_name;
    unloaded.load = false;
  }
  llvm::erase_if(m_loaded_cubins, unloading);
}

bool ProcessNVGPU::HasUnreportedLibraries() const {
  return !m_unreported_libraries.empty();
}

void ProcessNVGPU::ReportDyldStop() {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "NVGPU::ReportDyldStop()");

  m_is_faking_a_stop_for_dyld = true;
  // This stop answers a waiting interrupt, but it leaves the devices running,
  // so the suspension that Interrupt requested still reports itself.
  if (m_interrupt_state == InterruptState::Waiting)
    m_interrupt_state = InterruptState::StaleSuspension;
  ThreadNVGPU &thread = *GPUThreads().begin();
  thread.SetStoppedByDynamicLoader();
  Halt();
}

/// Release all pointers to ThreadNVGPU objects and clear the vector.
static void ReleaseAndClearThreads(
    std::vector<std::unique_ptr<NativeThreadProtocol>> &threads) {
  for (std::unique_ptr<NativeThreadProtocol> &thread : threads)
    thread.release();
  threads.clear();
}

ProcessNVGPU::~ProcessNVGPU() {
  // m_threads holds pointers to threads this process does not own: the
  // fallback thread is a member, and the GPU threads belong to m_devices.
  // Release them so that NativeProcessProtocol's destructor does not delete
  // them. The fallback thread is still in m_threads if the GPU never
  // suspended, for example after the debug API failed to initialize.
  ReleaseAndClearThreads(m_threads);
}

llvm::Expected<ProcessNVGPU::SuspendStop> ProcessNVGPU::OnAllDevicesSuspended(
    const CUDBGEvent::cases_st::allDevicesSuspended_st &event) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "NVGPU::OnAllDevicesSuspended()");

  // The API sends this event for a breakpoint, an exception, or a suspension
  // that Interrupt or StopAfterAttach requested. It also ends a step whose
  // warp has nothing left to run, as after the last instruction of a kernel.
  // Only a breakpoint and an exception have a broken or faulted device.
  bool is_interrupted = !event.brokenDevicesMask && !event.faultedDevicesMask;
  // Whatever suspended the devices, this stop ends the attach.
  bool ends_attach = std::exchange(m_attach_stop_pending, false);
  // A stale suspension that finds the client stepping again has ended that
  // step, which needs its stop: resuming would turn the step into a continue.
  if (is_interrupted && m_interrupt_state == InterruptState::StaleSuspension &&
      !ends_attach && !m_pending_step) {
    m_interrupt_state = InterruptState::None;
    // Events wait while the GPU process is stopped, so the client has resumed
    // from the stop that answered the interrupt. A resume from a dyld stop
    // leaves the devices to this suspension, and after a completed step, the
    // suspension comes once the devices run again.
    LLDB_LOG(log, "NVGPU::OnAllDevicesSuspended(). Resuming the devices "
                  "that a stale suspension suspended");
    llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
    if (!api)
      return api.takeError();
    if (llvm::Error err = ResumeDevices(*api))
      return std::move(err);
    return SuspendStop::None;
  }

  return PrepareSuspendStop(event.faultedDevicesMask, ends_attach,
                            /*stepped_warps=*/std::nullopt);
}

llvm::Expected<ProcessNVGPU::SuspendStop> ProcessNVGPU::OnSingleStepComplete(
    const CUDBGEvent::cases_st::singleStepComplete_st &event) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log,
           "NVGPU::OnSingleStepComplete(). Device {0}, SM {1}, warps {2:x}",
           event.dev, event.sm, event.finalWarpMask);

  // A run to a lane's PC and a native warp step use the same completion event.
  if (!m_pending_step)
    return SuspendStop::None;
  return PrepareSuspendStop(event.faultedDevicesMask,
                            std::exchange(m_attach_stop_pending, false),
                            event.finalWarpMask);
}

llvm::Expected<ProcessNVGPU::SuspendStop>
ProcessNVGPU::PrepareSuspendStop(uint64_t faulted_devices_mask,
                                 bool ends_attach,
                                 std::optional<uint64_t> stepped_warps) {
  Log *log = GetLog(GDBRLog::Plugin);
  std::optional<WarpStep> step = std::exchange(m_pending_step, std::nullopt);

  // This stop answers a waiting interrupt, whatever its reason. No event for
  // the suspension follows a breakpoint or an exception that suspended the
  // devices first: the driver reports that instead. One follows a step that
  // completed first, as it follows a dyld stop. If a dyld stop already answered
  // the interrupt, completing the step leaves that suspension outstanding.
  bool answers_interrupt = m_interrupt_state == InterruptState::Waiting;
  if (!stepped_warps)
    m_interrupt_state = InterruptState::None;
  else if (answers_interrupt)
    m_interrupt_state = InterruptState::StaleSuspension;

  if (llvm::Error err = m_devices.BatchUpdate(GetNextStopID()))
    return std::move(err);
  LLDB_LOGV(log, "Device info dump:\n{}", m_devices.Dump());

  ReleaseAndClearThreads(m_threads);

  // We report as the selected thread the first one that has an exception, or
  // else the first one that is at a breakpoint, or else the first one whose
  // step completed.
  std::optional<lldb::tid_t> exception_thread_id;
  std::optional<lldb::tid_t> breakpoint_thread_id;
  std::optional<lldb::tid_t> stepped_thread_id;
  bool waiting_for_lane = false;
  bool trap_before_breakpoint = false;
  const int sigtrap = UnixSignals::Create(GetArchitecture())
                          ->GetSignalNumberFromName("SIGTRAP");
  // Revisions 169 and 170 can report a stale breakpoint handle.
  const bool reliable_handles = GetAPIVersion().AtLeast(13, 2, 171);

  for (DeviceState &device : m_devices.GetDevices()) {
    for (SMState &sm : device.GetActiveSMs()) {
      for (WarpState &warp : sm.GetValidWarps()) {
        const auto handle =
            reliable_handles ? warp.GetHitBreakpointHandle() : std::nullopt;
        bool logged_unmatched = false;
        // The step ran every lane of its warp, and of the warps that it had
        // to run with it to pass a barrier. The driver reports those of the
        // step's SM alone.
        const nvgpu::PhysicalCoords &warp_coords = warp.GetPhysicalCoords();
        const bool ran_with_step =
            step && warp_coords.device == step->device &&
            warp_coords.sm == step->sm && warp_coords.warp &&
            (*warp_coords.warp == step->warp ||
             (*warp_coords.warp < 64 &&
              (stepped_warps.value_or(0) >> *warp_coords.warp) & 1));
        if (ran_with_step && !step->Contains(warp_coords))
          step->retry_warps.insert(warp.GetID());
        const bool ran_during_retry =
            step && step->retry_warps.contains(warp.GetID());
        for (ThreadState &thread_state : warp.GetValidThreads()) {
          ThreadNVGPU &thread = thread_state.GetThreadNVGPU();

          // The registry owns the threads; m_threads releases them above.
          m_threads.push_back(std::unique_ptr<NativeThreadProtocol>(&thread));
          StopReason stop_reason = thread.GetStopReason();
          if (stop_reason == eStopReasonBreakpoint) {
            const bool program_trap = handle == CUDBG_BREAKPOINT_HANDLE_TRAP;
            const bool at_breakpoint = m_breakpoint_addresses.contains(
                {device.GetDeviceId(), thread_state.GetPC()});
            // A compiled-in trap reports the PC of the following instruction.
            // Resuming lets its installed breakpoint deliver the actual hit.
            if (program_trap && at_breakpoint) {
              trap_before_breakpoint = true;
              thread.SetStopped();
            } else if (step && !at_breakpoint &&
                       handle == CUDBG_BREAKPOINT_HANDLE_INTERNAL) {
              // A step can leave a warp at one of the driver's own stepping
              // breakpoints, which is no stop of the program's.
              thread.SetStopped();
            } else {
              if (!breakpoint_thread_id)
                breakpoint_thread_id = thread.GetID();
              if (!at_breakpoint &&
                  handle != CUDBG_BREAKPOINT_HANDLE_INTERNAL) {
                thread.SetStoppedBySignal(sigtrap);
                if (!program_trap && !logged_unmatched) {
                  logged_unmatched = true;
                  LLDB_LOG(log,
                           "Reporting unmatched GPU breakpoint at {0:x} "
                           "as SIGTRAP (handle: {1})",
                           thread_state.GetPC(),
                           handle ? llvm::formatv("{0:x}", *handle).str()
                                  : std::string("none"));
                }
              }
            }
          } else if (stop_reason == eStopReasonException &&
                     !exception_thread_id) {
            exception_thread_id = thread.GetID();
          }
          if (!step)
            continue;
          if (!llvm::is_contained(step->tids, thread.GetID())) {
            // The client did not step this thread, and keeps the stop that it
            // had unless this one says that the thread ran.
            if (ran_with_step || ran_during_retry ||
                thread.GetStopReason() != eStopReasonNone)
              thread.SetImplicitlyResumed(true);
          } else if (stepped_warps &&
                     thread.GetStopReason() == eStopReasonNone) {
            if (step->tids.size() == 1 && thread_state.IsActive() == false) {
              // The warp finished a step while the selected lane was inactive.
              // Wait to report a trace until the lane is active. A breakpoint,
              // exception, or interrupt can still end the step first.
              waiting_for_lane = true;
              continue;
            }
            thread.SetStopped(eStopReasonTrace);
            if (!stepped_thread_id)
              stepped_thread_id = thread.GetID();
          }
        }
      }
    }
  }

  if ((waiting_for_lane || trap_before_breakpoint) && !breakpoint_thread_id &&
      !exception_thread_id && !stepped_thread_id && !faulted_devices_mask &&
      !answers_interrupt && !ends_attach) {
    // Keep the original step pending across these internal stops. Resuming
    // to deliver a breakpoint after a trap can also run the other warps.
    for (ThreadNVGPU &thread : GPUThreads()) {
      const WarpState &warp = thread.GetThreadState()->GetWarpState();
      if (trap_before_breakpoint && step &&
          !step->Contains(warp.GetPhysicalCoords()))
        step->retry_warps.insert(warp.GetID());
      thread.SetRunning();
    }
    llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
    if (!api)
      return api.takeError();
    if (trap_before_breakpoint) {
      if (llvm::Error err = ResumeDevices(*api))
        return std::move(err);
      m_pending_step = std::move(step);
    } else {
      StepWarp(*api, std::move(*step));
    }
    return SuspendStop::None;
  }

  // We need to report a fake thread in case no actual threads are found, as the
  // client doesn't support empty thread lists.
  if (m_threads.empty()) {
    m_fallback_thread.SetStopped(lldb::eStopReasonNone, "No threads found");
    m_threads.push_back(
        std::unique_ptr<NativeThreadProtocol>(&m_fallback_thread));
  }

  SetCurrentThreadID(exception_thread_id.value_or(breakpoint_thread_id.value_or(
      stepped_thread_id.value_or(m_threads.front()->GetID()))));
  // A thread that hit a breakpoint or raised an exception before the devices
  // stopped keeps that stop, which answers the interrupt or ends the attach.
  // A suspension that ends a step with no such thread has none to report
  // either: the driver sends it when the stepped warp is gone, as after the
  // last instruction of a kernel, and the step still has to end with a stop.
  SuspendStop stop = SuspendStop::Stopped;
  if ((answers_interrupt || ends_attach || step) && !exception_thread_id &&
      !breakpoint_thread_id && !stepped_thread_id) {
    // The client reads the signal in the GPU target's table, which
    // UnixSignals::Create picks from the triple, so the host's SIGSTOP would
    // read as another signal.
    int sigstop = UnixSignals::Create(GetArchitecture())
                      ->GetSignalNumberFromName("SIGSTOP");
    auto &thread = static_cast<ThreadNVGPU &>(*m_threads.front());
    thread.SetStoppedBySignal(sigstop);
    // The client takes no stop from a thread that it held during the step.
    if (step && !llvm::is_contained(step->tids, thread.GetID()))
      thread.SetImplicitlyResumed(true);
    // The CPU stops along with a stop that lldb-server makes to end an
    // attach or a step, but not with one that answers an interrupt, which
    // lldb can make just to send a packet.
    if (answers_interrupt && !ends_attach)
      stop = SuspendStop::Interrupted;
  }
  return stop;
}

void ProcessNVGPU::ReportFallbackStop(llvm::StringRef description) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "NVGPU::ReportFallbackStop(). {0}", description);

  ReleaseAndClearThreads(m_threads);
  m_fallback_thread.SetStopped(lldb::eStopReasonException, description);
  m_threads.push_back(
      std::unique_ptr<NativeThreadProtocol>(&m_fallback_thread));
  SetCurrentThreadID(m_fallback_thread.GetID());
  Halt();
}

void ProcessNVGPU::OnDebuggerAPIFault(std::string description) {
  MarkDebuggerAPIFaulted(std::move(description));
  ReportFallbackStop(*m_api_fault);
}

void ProcessNVGPU::MarkDebuggerAPIFaulted(std::string description) {
  ClearDebuggerAPI();
  m_api_fault = std::move(description);
}

ProcessNVGPU::Extension ProcessNVGPU::Manager::GetSupportedExtensions() const {
  return Extension::lldb_settings | Extension::address_spaces;
}

std::optional<GPUDynamicLoaderResponse>
ProcessNVGPU::GetGPUDynamicLoaderLibraryInfos(
    const GPUDynamicLoaderArgs &args) {
  GPUDynamicLoaderResponse response;
  if (args.full) {
    response.library_infos = m_all_libraries;
  } else {
    response.library_infos = std::move(m_unreported_libraries);
    m_unreported_libraries.clear();
  }

  return response;
}

NVGPUThreadRange ProcessNVGPU::GPUThreads() {
  return NVGPUThreadRange(m_threads);
}

llvm::Expected<const CUDBGAPI_st &> ProcessNVGPU::GetCudaAPI() {
  if (m_api)
    return *m_api;
  if (m_api_fault)
    return llvm::createStringError(*m_api_fault);
  return llvm::createStringError("The CUDA debugger API is not available");
}

std::vector<AddressSpaceInfo> ProcessNVGPU::GetAddressSpaces() {
  llvm::ArrayRef<AddressSpaceInfo> infos = nvgpu::GetAddressSpaceInfos();
  return {infos.begin(), infos.end()};
}

namespace {
/// The address space of a memory access and, if the space is thread-specific,
/// the coordinates of the thread whose memory it is.
struct MemoryAccess {
  const AddressSpaceInfo &info;
  nvgpu::PhysicalCoords physical;
};
} // namespace

/// Checks that \p process_addr names an address space and, for a
/// thread-specific one, a thread with the current coordinates that the space
/// needs. \p action starts the error messages, as "Reading from" does.
static llvm::Expected<MemoryAccess>
ResolveMemoryAccess(ProcessNVGPU &process, const ProcessAddress &process_addr,
                    llvm::StringRef action) {
  const lldb::addr_space_t addr_space =
      process_addr.IsInDefaultAddressSpace()
          ? static_cast<lldb::addr_space_t>(AddressSpace::GlobalStorage)
          : process_addr.GetAddressSpace();

  const AddressSpaceInfo *info = nvgpu::FindAddressSpaceInfo(addr_space);
  if (!info)
    return createStringErrorFmt("Invalid address space '{0}'", addr_space);

  NativeThreadProtocol *thread = nullptr;
  if (std::optional<lldb::tid_t> tid = process_addr.GetThreadID()) {
    thread = process.GetThreadByID(*tid);
    if (!thread)
      return createStringErrorFmt("Invalid thread ID {0:x}", *tid);
  }

  if (!info->is_thread_specific)
    return MemoryAccess{*info, {}};

  // At a module-load stop the GPU keeps running, and another thread may have
  // this one's coordinates by now.
  auto *nv_thread = static_cast<ThreadNVGPU *>(thread);
  std::optional<nvgpu::ThreadCoords> coords =
      nv_thread ? nv_thread->GetCurrentThreadCoords() : std::nullopt;
  if (!coords)
    return createStringErrorFmt(
        "{0} address space '{1}' requires a current CUDA thread", action,
        info->name);

  const nvgpu::PhysicalCoords &physical = coords->physical;
  if (!physical.device || !physical.sm || !physical.warp)
    return createStringErrorFmt("{0} address space '{1}' requires known CUDA "
                                "device, SM, and warp coordinates",
                                action, info->name);

  if ((addr_space == AddressSpace::LocalStorage ||
       addr_space == AddressSpace::GenericStorage) &&
      !physical.lane)
    return createStringErrorFmt(
        "{0} address space '{1}' requires a known CUDA lane coordinate", action,
        info->name);

  return MemoryAccess{*info, physical};
}

Status ProcessNVGPU::ReadMemory(const ProcessAddress &process_addr, void *buf,
                                size_t size, size_t &bytes_read) {
  bytes_read = 0;
  llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
  if (!api)
    return Status::FromError(api.takeError());

  llvm::Expected<MemoryAccess> access =
      ResolveMemoryAccess(*this, process_addr, "Reading from");
  if (!access)
    return Status::FromError(access.takeError());

  const lldb::addr_t addr = process_addr.GetValue();
  const lldb::addr_space_t addr_space = access->info.space_id;
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGV(log, "NVGPU::ReadMemory(). addr: {}, address space: {}, size: {}",
            addr, addr_space, size);

  if (!access->info.is_thread_specific) {
    // Const storage can be read as global storage.
    CUDBGResult res = api->readGlobalMemory(addr, buf, size);
    if (res != CUDBG_SUCCESS)
      return Status::FromErrorString(cudbgGetErrorString(res));

    bytes_read = size;
    return Status();
  }

  const nvgpu::PhysicalCoords &physical = access->physical;

  CUDBGResult res;
  switch (addr_space) {
  case AddressSpace::LocalStorage: {
    res = api->readLocalMemory(*physical.device, *physical.sm, *physical.warp,
                               *physical.lane, addr, buf, size);
    break;
  }
  case AddressSpace::ParamStorage: {
    res = api->readParamMemory(*physical.device, *physical.sm, *physical.warp,
                               addr, buf, size);
    break;
  }
  case AddressSpace::SharedStorage: {
    res = api->readSharedMemory(*physical.device, *physical.sm, *physical.warp,
                                addr, buf, size);
    break;
  }
  case AddressSpace::GenericStorage: {
    res = api->readGenericMemory(*physical.device, *physical.sm, *physical.warp,
                                 *physical.lane, addr, buf, size);
    break;
  }
  default:
    return Status::FromErrorStringWithFormatv("Invalid address space '{}'",
                                              addr_space);
  }

  if (res != CUDBG_SUCCESS)
    return Status::FromErrorString(cudbgGetErrorString(res));

  bytes_read = size;
  return Status();
}

Status ProcessNVGPU::WriteMemory(const ProcessAddress &process_addr,
                                 const void *buf, size_t size,
                                 size_t &bytes_written) {
  bytes_written = 0;
  llvm::Expected<const CUDBGAPI_st &> api = GetCudaAPI();
  if (!api)
    return Status::FromError(api.takeError());

  llvm::Expected<MemoryAccess> access =
      ResolveMemoryAccess(*this, process_addr, "Writing to");
  if (!access)
    return Status::FromError(access.takeError());

  const lldb::addr_t addr = process_addr.GetValue();
  const lldb::addr_space_t addr_space = access->info.space_id;
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOGV(log,
            "NVGPU::WriteMemory(). addr: {0:x}, address space: {1}, size: {2}",
            addr, addr_space, size);

  if (!access->info.is_thread_specific) {
    // Const storage can be written as global storage.
    CUDBGResult res = api->writeGlobalMemory(addr, buf, size);
    if (res != CUDBG_SUCCESS)
      return Status::FromErrorString(cudbgGetErrorString(res));

    bytes_written = size;
    return Status();
  }

  const nvgpu::PhysicalCoords &physical = access->physical;

  CUDBGResult res;
  switch (addr_space) {
  case AddressSpace::LocalStorage: {
    res = api->writeLocalMemory(*physical.device, *physical.sm, *physical.warp,
                                *physical.lane, addr, buf, size);
    break;
  }
  case AddressSpace::ParamStorage: {
    res = api->writeParamMemory(*physical.device, *physical.sm, *physical.warp,
                                addr, buf, size);
    break;
  }
  case AddressSpace::SharedStorage: {
    res = api->writeSharedMemory(*physical.device, *physical.sm, *physical.warp,
                                 addr, buf, size);
    break;
  }
  case AddressSpace::GenericStorage: {
    res =
        api->writeGenericMemory(*physical.device, *physical.sm, *physical.warp,
                                *physical.lane, addr, buf, size);
    break;
  }
  default:
    return Status::FromErrorStringWithFormatv("Invalid address space '{}'",
                                              addr_space);
  }

  if (res != CUDBG_SUCCESS)
    return Status::FromErrorString(cudbgGetErrorString(res));

  bytes_written = size;
  return Status();
}

void ProcessNVGPU::OnNativeProcessExit(const WaitStatus &exit_status) {
  Log *log = GetLog(GDBRLog::Plugin);
  LLDB_LOG(log, "NVGPU::OnNativeProcessExit(). exit_status: {}", exit_status);
  // Set our exit status to match the native process and notify delegates.
  std::lock_guard<std::recursive_mutex> guard(m_state_mutex);
  SetExitStatus(exit_status, /*bNotifyStateChange=*/true);
}

std::vector<std::string> ProcessNVGPU::GetStructuredDataPlugins() {
  return {"nvgpu-monitor"};
}
