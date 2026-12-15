//===-- EventDrainTests.cpp -----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LLDBServerPluginNVGPU.h"
#include "Plugins/Process/gdb-remote/GDBRemoteCommunicationClient.h"
#include "Plugins/Process/gdb-remote/GDBRemoteCommunicationServerLLGS.h"
#include "TestDebuggerAPI.h"
#include "TestingSupport/Host/NativeProcessTestUtils.h"
#include "TestingSupport/SubsystemRAII.h"
#include "lldb/Host/ConnectionFileDescriptor.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/Host.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Host/MainLoop.h"
#include "lldb/Host/Pipe.h"
#include "lldb/Host/ProcessLaunchInfo.h"
#include "lldb/Host/Socket.h"
#include "lldb/Utility/DataEncoder.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/Predicate.h"
#include "lldb/Utility/StringExtractorGDBRemote.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Object/ELFTypes.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Testing/Support/Error.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::lldb_server;
using process_gdb_remote::GDBRemoteCommunication;
using process_gdb_remote::GDBRemoteCommunicationServerLLGS;
using testing::HasSubstr;
using testing::Not;
using testing::StartsWith;

namespace {

constexpr auto s_packet_timeout = std::chrono::seconds(5);
constexpr addr_t s_attach_fd_address = 2;

// A header-only CUDA ELF is sufficient to report a module load.
llvm::object::ELF64LE::Ehdr MakeTestELFHeader() {
  llvm::object::ELF64LE::Ehdr header{};
  std::copy_n(llvm::ELF::ElfMagic, 4, header.e_ident);
  header.e_ident[llvm::ELF::EI_CLASS] = llvm::ELF::ELFCLASS64;
  header.e_ident[llvm::ELF::EI_DATA] = llvm::ELF::ELFDATA2LSB;
  header.e_ident[llvm::ELF::EI_VERSION] = llvm::ELF::EV_CURRENT;
  header.e_type = llvm::ELF::ET_EXEC;
  header.e_machine = llvm::ELF::EM_CUDA;
  header.e_version = llvm::ELF::EV_CURRENT;
  header.e_ehsize = sizeof(header);
  header.e_shentsize = sizeof(llvm::object::ELF64LE::Shdr);
  return header;
}

CUDBGEvent MakeElfLoadedEvent(uint64_t handle) {
  CUDBGEvent event{};
  event.kind = CUDBG_EVENT_ELF_IMAGE_LOADED;
  auto &image = event.cases.elfImageLoaded;
  image.context = 1;
  image.module = handle;
  image.size = sizeof(llvm::object::ELF64LE::Ehdr);
  image.handle = handle;
  return event;
}

CUDBGEvent MakeSuspendedEvent(uint64_t broken_devices_mask) {
  CUDBGEvent event{};
  event.kind = CUDBG_EVENT_ALL_DEVICES_SUSPENDED;
  event.cases.allDevicesSuspended.brokenDevicesMask = broken_devices_mask;
  return event;
}

// The threads that the stop reply \p stop lists as implicitly resumed.
std::vector<std::string> ImplicitlyResumedThreads(llvm::StringRef stop) {
  llvm::SmallVector<llvm::StringRef, 3> tids;
  stop.split(";implicitly_resumed_threads:")
      .second.split(';')
      .first.split(tids, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  return {tids.begin(), tids.end()};
}

// Stand in for the inferior's memory during the late-attach handshake.
class TestNativeProcess : public MockProcess<NativeProcessProtocol> {
public:
  TestNativeProcess(NativeDelegate &delegate, int attach_fd)
      : MockProcess(delegate, HostInfo::GetArchitecture(),
                    Host::GetCurrentProcessID()),
        m_attach_fd(attach_fd) {
    SetState(eStateStopped, /*notify_delegates=*/false);
  }

  Status WriteMemory(addr_t, const void *, size_t size,
                     size_t &written) override {
    written = size;
    return Status();
  }

  Status ReadMemory(const ProcessAddress &address, void *buffer, size_t size,
                    size_t &read) override {
    DataEncoder encoded;
    encoded.AppendU32(address.GetValue() == s_attach_fd_address ? m_attach_fd
                                                                : 1);
    DataExtractor data(encoded.GetData().data(), encoded.GetByteSize(),
                       encoded.GetByteOrder(), encoded.GetAddressByteSize());
    read = data.CopyData(0, size, buffer);
    return Status();
  }

private:
  int m_attach_fd;
};

class TestNativeManager : public NativeProcessProtocol::Manager {
public:
  TestNativeManager(MainLoop &loop, const Pipe &attach_pipe)
      : Manager(loop), m_attach_pipe(attach_pipe) {}

  llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
  Launch(ProcessLaunchInfo &,
         NativeProcessProtocol::NativeDelegate &delegate) override {
    return std::make_unique<TestNativeProcess>(
        delegate, m_attach_pipe.GetWriteFileDescriptor());
  }

  llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
  Attach(lldb::pid_t, NativeProcessProtocol::NativeDelegate &) override {
    return llvm::createStringError("Unexpected native attach");
  }

private:
  const Pipe &m_attach_pipe;
};

struct TestRemoteClient
    : public process_gdb_remote::GDBRemoteCommunicationClient {
  using GDBRemoteCommunicationClient::ReadPacket;
  using GDBRemoteCommunicationClient::SendPacketNoLock;
  using GDBRemoteCommunicationClient::SendRawPacketNoLock;
};

// Give the test the GPU process, which only the GPU loop thread may use.
struct TestPluginNVGPU : public LLDBServerPluginNVGPU {
  using LLDBServerPluginNVGPU::LLDBServerPluginNVGPU;

  ProcessNVGPU *GetGPUProcessForTest() {
    return static_cast<ProcessNVGPU *>(m_gdb_server->GetCurrentProcess());
  }
};

class NVGPUEventDrainTest : public testing::Test {
protected:
  enum class Scenario {
    FailedAck,
    SuccessfulAck,
    SharedBreakpoint,
    FailedDeviceSnapshot,
    InternalError,
    ExitDuringEventFetch,
    ExitDuringCubinFetch,
    ExitDuringDeviceSnapshot,
    ExitDuringAcknowledgement,
    StaleSuspension
  };

  void ConnectAndContinue(Scenario scenario = Scenario::FailedAck);

  // Stop at a warp with two lanes, of which the second runs, on a driver that
  // can step it. Returns the stop reply.
  std::string ConnectAndStopAtWarp() {
    m_has_warp = true;
    m_api_revision = 171;
    ConnectAndContinue(Scenario::SuccessfulAck);
    return ReadPacket();
  }

  // Step the thread that \p stop reports.
  void StepStoppedThread(llvm::StringRef stop) {
    const llvm::StringRef thread =
        stop.split("thread:").second.split(';').first;
    ASSERT_FALSE(thread.empty());
    ASSERT_EQ(m_client.SendPacketNoLock("vCont;s:" + thread.str()),
              GDBRemoteCommunication::PacketResult::Success);
  }

  // Continue thread \p tid alone, as the client runs a stepped thread to the
  // temporary breakpoint of a source-level step.
  void ContinueThread(llvm::StringRef tid) {
    ASSERT_EQ(m_client.SendPacketNoLock("vCont;c:" + tid.str()),
              GDBRemoteCommunication::PacketResult::Success);
  }

  // The threads that the GPU process publishes, in the order of their lanes.
  std::vector<std::string> ListThreads() {
    const std::string reply = Request("qfThreadInfo");
    EXPECT_THAT(reply, StartsWith("m"));
    llvm::SmallVector<llvm::StringRef, 3> tids;
    llvm::StringRef(reply).drop_front().split(tids, ',');
    return {tids.begin(), tids.end()};
  }

  // Set a breakpoint at \p address, as the client does before a resume.
  void SetBreakpoint(lldb::addr_t address) {
    ASSERT_EQ(Request(llvm::formatv("Z0,{0:x-},1", address).str()), "OK");
  }

  std::string Request(llvm::StringRef packet) {
    EXPECT_EQ(m_client.SendPacketNoLock(packet),
              GDBRemoteCommunication::PacketResult::Success);
    return ReadPacket();
  }

  void Continue() {
    ASSERT_EQ(m_client.SendPacketNoLock("c"),
              GDBRemoteCommunication::PacketResult::Success);
  }

  void Interrupt() {
    ASSERT_EQ(m_client.SendRawPacketNoLock("\x03", /*skip_ack=*/true),
              GDBRemoteCommunication::PacketResult::Success);
  }

  std::string ReadPacket() {
    StringExtractorGDBRemote packet;
    EXPECT_EQ(m_client.ReadPacket(packet, s_packet_timeout, false),
              GDBRemoteCommunication::PacketResult::Success);
    return packet.GetStringRef().str();
  }

  void ExpectDebuggerAPIFault(const char *message, unsigned expected_acks) {
    const std::string monitor = ReadPacket();
    ASSERT_THAT(monitor, HasSubstr("nvgpu-monitor"));
    EXPECT_THAT(monitor, HasSubstr(message));
    const std::string stop = ReadPacket();
    ASSERT_THAT(stop, StartsWith("T"));
    EXPECT_THAT(stop, HasSubstr("reason:exception;"));
    const llvm::StringRef description =
        llvm::StringRef(stop).split("description:").second.split(';').first;
    EXPECT_THAT(llvm::fromHex(description), HasSubstr(message));

    JoinGPULoop();
    EXPECT_EQ(m_acknowledgements.load(), expected_acks);
  }

  // Join the GPU loop, so that an acknowledgement after the stop is counted
  // too.
  void JoinGPULoop() { m_plugin.reset(); }

  void TearDown() override {
    m_plugin.reset();
    m_client.Disconnect();
    s_active_test = nullptr;
  }

  Predicate<bool> m_initial_drain_complete{false};
  std::atomic<unsigned> m_acknowledgements{0};
  // How many acknowledgements came before the device state was read, or -1
  // until it is read.
  std::atomic<int> m_acknowledgements_at_snapshot{-1};
  // What the GPU process looked like between a debugger API fault after
  // native exit and the report of the exit.
  std::atomic<bool> m_seen_before_exit{false};
  std::atomic<bool> m_api_faulted_before_exit{false};
  // How a warp step ends.
  enum class StepEnd {
    // With the warp at one of the driver's stepping breakpoints.
    Completes,
    // A module load answers an interrupt before the step completes.
    CompletesAfterDyldStop,
    // With the devices suspended at a program's breakpoint instead.
    HitsBreakpoint,
    // With the devices suspended and the warp gone.
    WarpExits,
    // With the devices suspended at a trap that the program contains. The
    // warp is past the trap, at the breakpoint that follows it, which stops
    // the devices again once they resume.
    HitsTrap,
  };
  StepEnd m_step_end = StepEnd::Completes;
  CUDBGResult m_step_result = CUDBG_SUCCESS;
  std::atomic<unsigned> m_steps{0};
  std::atomic<unsigned> m_resumes{0};
  std::atomic<unsigned> m_suspends{0};
  std::vector<std::pair<uint32_t, uint64_t>> m_breakpoint_sets;
  // The revision of API 13.2 that the driver advertises.
  uint32_t m_api_revision = 0;
  // Whether the device snapshot shows a warp, and the handle of the
  // breakpoint that the warp is at.
  bool m_has_warp = false;
  std::optional<CUDBGBreakpointHandle> m_warp_handle;
  // When present, a second device has one live lane.
  std::optional<lldb::addr_t> m_held_warp_pc;
  // Whether a module loads before the devices next stop at a breakpoint.
  bool m_module_load_on_resume = false;

private:
  static CUDBGAPI_st MakeDebuggerAPI();

  static inline NVGPUEventDrainTest *s_active_test = nullptr;
  // The GPU loop owns the queue and notifier after the plug-in connects.
  std::deque<CUDBGEvent> m_events;
  std::optional<CUDBGEvent> m_deferred_step_complete;
  uint64_t m_broken_devices = 1;
  lldb::addr_t m_warp_pc = 0x1000;
  void (*m_notify)(void *) = nullptr;
  void *m_notify_data = nullptr;
  CUDBGAPI_st m_api = MakeDebuggerAPI();
  SubsystemRAII<FileSystem, HostInfo, Socket> m_subsystems;
  MainLoop m_native_loop, m_gpu_loop;
  Pipe m_attach_pipe;
  TestNativeManager m_native_manager{m_native_loop, m_attach_pipe};
  GDBRemoteCommunicationServerLLGS m_native_server{
      m_native_loop, m_native_manager, "nvgpu-test-native"};
  std::unique_ptr<TestPluginNVGPU> m_plugin;
  TestPluginNVGPU *m_plugin_to_exit = nullptr;
  Scenario m_scenario = Scenario::FailedAck;
  TestRemoteClient m_client;
};

CUDBGAPI_st NVGPUEventDrainTest::MakeDebuggerAPI() {
  CUDBGAPI_st api{};
  api.initialize = [] { return CUDBG_SUCCESS; };
  api.finalize = [] { return CUDBG_SUCCESS; };
  api.getSupportedDebuggerCapabilities = [](CUDBGCapabilityFlags *flags) {
    *flags = static_cast<CUDBGCapabilityFlags>(
        CUDBG_DEBUGGER_CAPABILITY_SUSPEND_EVENTS |
        CUDBG_DEBUGGER_CAPABILITY_NO_CONTEXT_PUSH_POP_EVENTS);
    return CUDBG_SUCCESS;
  };
  api.getNumDevices = [](uint32_t *count) {
    const Scenario scenario = s_active_test->m_scenario;
    const bool has_device = scenario == Scenario::FailedAck ||
                            scenario == Scenario::SuccessfulAck ||
                            scenario == Scenario::SharedBreakpoint ||
                            scenario == Scenario::FailedDeviceSnapshot ||
                            scenario == Scenario::ExitDuringDeviceSnapshot ||
                            scenario == Scenario::ExitDuringAcknowledgement;
    *count = has_device ? 1 : 0;
    if (has_device && s_active_test->m_held_warp_pc)
      ++*count;
    return CUDBG_SUCCESS;
  };
  api.getNumSMs = [](uint32_t, uint32_t *count) {
    *count = 1;
    return CUDBG_SUCCESS;
  };
  api.getNumWarps = api.getNumSMs;
  api.getNumLanes = [](uint32_t, uint32_t *count) {
    *count = 2;
    return CUDBG_SUCCESS;
  };
  api.getGridStatus = [](uint32_t, uint64_t, CUDBGGridStatus *status) {
    *status = CUDBG_GRID_STATUS_ACTIVE;
    return CUDBG_SUCCESS;
  };
  api.getGridInfo = [](uint32_t, uint64_t, CUDBGGridInfo *info) {
    *info = {};
    info->context = 1;
    info->blockDim = {2, 1, 1};
    info->gridDim = {1, 1, 1};
    return CUDBG_SUCCESS;
  };
  api.readWarpResources = [](uint32_t, uint32_t, uint32_t,
                             CUDBGWarpResources *resources) {
    *resources = {};
    resources->numRegisters = 1;
    return CUDBG_SUCCESS;
  };
  api.readRegisterRange60 = [](uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                               uint32_t count, uint32_t *regs) {
    std::fill_n(regs, count, 0);
    return CUDBG_SUCCESS;
  };
  api.getDeviceInfoSizes = [](uint32_t, CUDBGDeviceInfoSizes *sizes) {
    *sizes = {};
    sizes->deviceInfoSize = sizeof(CUDBGDeviceInfo);
    sizes->deviceInfoAttributeSizes[CUDBG_DEVICE_ATTRIBUTE_SM_ACTIVE_MASK] = 1;
    sizes->smInfoSize = sizeof(CUDBGSMInfo);
    sizes->warpInfoSize = sizeof(CUDBGWarpInfo);
    sizes->warpInfoAttributeSizes[CUDBG_WARP_ATTRIBUTE_HIT_BREAKPOINT_HANDLE] =
        sizeof(CUDBGBreakpointHandle);
    sizes->laneInfoSize = sizeof(CUDBGLaneInfo);
    sizes->requiredBufferSize = sizeof(CUDBGDeviceInfo) + 1 +
                                sizeof(CUDBGSMInfo) + sizeof(CUDBGWarpInfo) +
                                sizeof(CUDBGBreakpointHandle) +
                                2 * sizeof(CUDBGLaneInfo);
    return CUDBG_SUCCESS;
  };
  api.getDeviceInfo = [](uint32_t dev, CUDBGDeviceInfoQueryType_t query,
                         void *buffer, uint32_t size, uint32_t *length) {
    NVGPUEventDrainTest &test = *s_active_test;
    if (test.m_scenario == Scenario::FailedDeviceSnapshot)
      return CUDBG_ERROR_COMMUNICATION_FAILURE;
    DataEncoder encoded;
    encoded.AppendU32(query);
    encoded.AppendU32(1u << CUDBG_DEVICE_ATTRIBUTE_SM_ACTIVE_MASK);
    // Without a warp, the only SM is inactive.
    encoded.AppendU8(test.m_has_warp ? 1 : 0);
    if (test.m_has_warp) {
      encoded.AppendU64(1);       // Valid warps.
      encoded.AppendU64((test.m_broken_devices >> dev) & 1);
      encoded.AppendU32(0);       // SM attributes.
      encoded.AppendU64(1);       // Grid ID.
      for (int i = 0; i < 6; ++i) // Block and base thread coordinates.
        encoded.AppendU32(0);
      encoded.AppendU32(dev == 0 ? 3 : 2); // Valid lanes.
      encoded.AppendU32(2); // Active lanes.
      const auto handle = dev == 0 ? test.m_warp_handle : std::nullopt;
      encoded.AppendU32(
          handle ? 1u << CUDBG_WARP_ATTRIBUTE_HIT_BREAKPOINT_HANDLE : 0);
      if (handle)
        encoded.AppendU64(*handle);
      if (dev == 0)
        encoded.AppendU64(0xff0); // The lane that does not run.
      encoded.AppendU64(dev == 0 ? test.m_warp_pc : *test.m_held_warp_pc);
    }
    DataExtractor data(encoded.GetData().data(), encoded.GetByteSize(),
                       encoded.GetByteOrder(), encoded.GetAddressByteSize());
    if (size < encoded.GetByteSize())
      return CUDBG_ERROR_INVALID_ARGS;
    *length = data.CopyData(0, encoded.GetByteSize(), buffer);
    if (*length != encoded.GetByteSize())
      return CUDBG_ERROR_INVALID_ARGS;
    test.m_acknowledgements_at_snapshot =
        static_cast<int>(test.m_acknowledgements.load());
    if (test.m_scenario == Scenario::ExitDuringDeviceSnapshot)
      test.m_plugin_to_exit->NativeProcessDidExit(
          WaitStatus(WaitStatus::Exit, 0));
    return CUDBG_SUCCESS;
  };
  api.setNotifyNewEventCallback31 = [](void (*notify)(void *), void *data) {
    s_active_test->m_notify = notify;
    s_active_test->m_notify_data = data;
    return CUDBG_SUCCESS;
  };
  api.resumeDevice = api.suspendDevice = [](uint32_t dev) {
    ADD_FAILURE() << "Unexpected per-device run control on device " << dev;
    return CUDBG_ERROR_INTERNAL;
  };
  api.resumeAllDevices = [] {
    NVGPUEventDrainTest &test = *s_active_test;
    ++test.m_resumes;
    if (test.m_scenario == Scenario::SharedBreakpoint) {
      // Run until interrupted. The first continue after the interrupt hits
      // the new breakpoint. The next advances that warp past the hit while
      // the second device reaches the same address.
      if (test.m_resumes == 2)
        test.m_events.push_back(MakeSuspendedEvent(1));
      else if (test.m_resumes == 3) {
        test.m_warp_pc += 0x10;
        *test.m_held_warp_pc = 0x1000;
        test.m_events.push_back(MakeSuspendedEvent(2));
      }
    } else if (test.m_scenario == Scenario::InternalError) {
      CUDBGEvent event{};
      event.kind = CUDBG_EVENT_INTERNAL_ERROR;
      event.cases.internalError.errorType = CUDBG_ERROR_COMMUNICATION_FAILURE;
      test.m_events.push_back(event);
    } else if (test.m_scenario == Scenario::ExitDuringCubinFetch) {
      test.m_events.push_back(MakeElfLoadedEvent(1));
    } else if (test.m_scenario != Scenario::StaleSuspension) {
      // A warp that resumes past a trap hits the breakpoint that it is at.
      if (test.m_warp_handle == CUDBG_BREAKPOINT_HANDLE_TRAP) {
        test.m_warp_handle.reset();
        if (test.m_held_warp_pc)
          *test.m_held_warp_pc += 0x10;
      }
      // The first continue after the trace delivers the interrupt's suspension.
      // When the server resumes again, the warp reaches a program breakpoint.
      const bool at_breakpoint =
          !(test.m_step_end == StepEnd::CompletesAfterDyldStop &&
            test.m_resumes == 2);
      if (std::exchange(test.m_module_load_on_resume, false))
        test.m_events.push_back(MakeElfLoadedEvent(1));
      test.m_events.push_back(MakeSuspendedEvent(at_breakpoint));
    }
    return CUDBG_SUCCESS;
  };
  api.getAdjustedCodeAddress = [](uint32_t, uint64_t address,
                                  uint64_t *adjusted, CUDBGAdjAddrAction) {
    *adjusted = address;
    return CUDBG_SUCCESS;
  };
  api.setBreakpoint = [](uint32_t dev, uint64_t address) {
    s_active_test->m_breakpoint_sets.emplace_back(dev, address);
    return CUDBG_SUCCESS;
  };
  api.unsetBreakpoint = [](uint32_t dev, uint64_t address) {
    ADD_FAILURE() << "Unexpected breakpoint removal on device " << dev;
    return CUDBG_SUCCESS;
  };
  api.singleStepWarp = [](uint32_t dev, uint32_t sm, uint32_t warp, uint32_t,
                          uint32_t steps, uint32_t flags, uint64_t *) {
    NVGPUEventDrainTest &test = *s_active_test;
    ++test.m_steps;
    EXPECT_EQ(steps, 1u);
    EXPECT_TRUE(flags & CUDBG_SINGLE_STEP_FLAGS_NON_BLOCKING);
    if (test.m_step_result != CUDBG_SUCCESS)
      return test.m_step_result;
    switch (test.m_step_end) {
    case StepEnd::Completes:
    case StepEnd::CompletesAfterDyldStop: {
      CUDBGEvent event{};
      event.kind = CUDBG_EVENT_SINGLE_STEP_COMPLETE;
      auto &step = event.cases.singleStepComplete;
      step.dev = dev;
      step.sm = sm;
      step.context = 1;
      step.originalWarpMask = step.finalWarpMask = uint64_t{1} << warp;
      step.type = CUDBG_SINGLE_STEP_TYPE_SINGLE_STEP_WARP;
      test.m_warp_handle = CUDBG_BREAKPOINT_HANDLE_INTERNAL;
      if (test.m_step_end == StepEnd::CompletesAfterDyldStop)
        test.m_deferred_step_complete = event;
      else
        test.m_events.push_back(event);
      break;
    }
    case StepEnd::HitsBreakpoint:
      test.m_events.push_back(MakeSuspendedEvent(1));
      break;
    case StepEnd::WarpExits:
      test.m_has_warp = false;
      test.m_events.push_back(MakeSuspendedEvent(0));
      break;
    case StepEnd::HitsTrap:
      test.m_warp_handle = CUDBG_BREAKPOINT_HANDLE_TRAP;
      test.m_events.push_back(MakeSuspendedEvent(1));
      break;
    }
    return CUDBG_SUCCESS;
  };
  api.suspendAllDevices = [](uint32_t non_blocking) {
    EXPECT_EQ(non_blocking, 1u);
    NVGPUEventDrainTest &test = *s_active_test;
    ++test.m_suspends;
    if (test.m_scenario == Scenario::SharedBreakpoint)
      test.m_events.push_back(MakeSuspendedEvent(0));
    else
      test.m_events.push_back(MakeElfLoadedEvent(1));
    if (test.m_deferred_step_complete) {
      test.m_events.push_back(*test.m_deferred_step_complete);
      test.m_deferred_step_complete.reset();
    }
    test.m_notify(test.m_notify_data);
    return CUDBG_SUCCESS;
  };
  api.getNextEvent = [](CUDBGEventQueueType queue, CUDBGEvent *event) {
    EXPECT_EQ(queue, CUDBG_EVENT_QUEUE_TYPE_SYNC);
    NVGPUEventDrainTest &test = *s_active_test;
    if (test.m_events.empty()) {
      if (test.m_scenario == Scenario::StaleSuspension)
        test.m_initial_drain_complete.SetValue(true, eBroadcastOnChange);
      return CUDBG_ERROR_NO_EVENT_AVAILABLE;
    }
    if (test.m_scenario == Scenario::ExitDuringEventFetch) {
      // Look at the GPU process once the drain has reported the fault, before
      // the exit that NativeProcessDidExit queues as a pending callback. The
      // loop runs its callbacks in time order once the drain returns, and
      // pending callbacks are due at the epoch, so this one goes first.
      test.m_gpu_loop.AddCallback(
          [&test](MainLoopBase &) {
            ProcessNVGPU *gpu = test.m_plugin_to_exit->GetGPUProcessForTest();
            if (!gpu || gpu->GetState() == eStateExited)
              return;
            test.m_seen_before_exit = true;
            test.m_api_faulted_before_exit =
                gpu->HasDebuggerAPIFaulted() && !gpu->GetDebuggerAPI();
          },
          MainLoopBase::TimePoint() - std::chrono::nanoseconds(1));
      test.m_plugin_to_exit->NativeProcessDidExit(
          WaitStatus(WaitStatus::Exit, 0));
      return CUDBG_ERROR_INTERNAL;
    }

    *event = test.m_events.front();
    test.m_events.pop_front();
    if (event->kind == CUDBG_EVENT_ALL_DEVICES_SUSPENDED)
      test.m_broken_devices =
          event->cases.allDevicesSuspended.brokenDevicesMask;
    return CUDBG_SUCCESS;
  };
  api.getElfImageByHandle = [](uint32_t, uint64_t, CUDBGElfImageType,
                               void *buffer, uint64_t size) {
    const llvm::object::ELF64LE::Ehdr header = MakeTestELFHeader();
    DataExtractor image(&header, sizeof(header), eByteOrderLittle, 8);
    if (image.CopyData(0, size, buffer) != size)
      return CUDBG_ERROR_INVALID_ARGS;
    if (s_active_test->m_scenario == Scenario::ExitDuringCubinFetch)
      s_active_test->m_plugin_to_exit->NativeProcessDidExit(
          WaitStatus(WaitStatus::Exit, 0));
    return CUDBG_SUCCESS;
  };
  api.acknowledgeSyncEvents = [] {
    NVGPUEventDrainTest &test = *s_active_test;
    unsigned acknowledgements = ++test.m_acknowledgements;
    if (test.m_scenario == Scenario::ExitDuringAcknowledgement) {
      // A host thread that the acknowledgement lets go on ends the
      // application.
      test.m_plugin_to_exit->NativeProcessDidExit(
          WaitStatus(WaitStatus::Exit, 0));
      return CUDBG_SUCCESS;
    }
    if (test.m_scenario == Scenario::SuccessfulAck ||
        test.m_scenario == Scenario::SharedBreakpoint ||
        test.m_scenario == Scenario::ExitDuringDeviceSnapshot)
      return CUDBG_SUCCESS;
    if (test.m_scenario != Scenario::StaleSuspension)
      return CUDBG_ERROR_UNINITIALIZED;

    if (acknowledgements == 1) {
      // Continuing from the dyld stop acknowledges the first module load.
      // Model two events already pending, with no new driver notification.
      test.m_events.push_back(MakeSuspendedEvent(0));
      test.m_events.push_back(MakeElfLoadedEvent(2));
    }
    return CUDBG_SUCCESS;
  };
  return api;
}

void NVGPUEventDrainTest::ConnectAndContinue(Scenario scenario) {
  ASSERT_THAT_ERROR(m_attach_pipe.CreateNew().ToError(), llvm::Succeeded());

  ProcessLaunchInfo launch;
  launch.GetArguments().AppendArgument("/pretend/native");
  m_native_server.SetLaunchInfo(launch);
  ASSERT_THAT_ERROR(m_native_server.LaunchProcess().ToError(),
                    llvm::Succeeded());

  std::string load_error;
  llvm::sys::DynamicLibrary library =
      llvm::sys::DynamicLibrary::getPermanentLibrary(TEST_DEBUGGER_API_LIBRARY,
                                                     &load_error);
  ASSERT_TRUE(library.isValid()) << load_error;
  auto set_test_table = reinterpret_cast<decltype(&SetDebuggerAPITestTable)>(
      library.getAddressOfSymbol("SetDebuggerAPITestTable"));
  ASSERT_NE(set_test_table, nullptr);
  set_test_table(&m_api);
  auto set_test_revision =
      reinterpret_cast<decltype(&SetDebuggerAPITestRevision)>(
          library.getAddressOfSymbol("SetDebuggerAPITestRevision"));
  ASSERT_NE(set_test_revision, nullptr);
  set_test_revision(m_api_revision);

  m_plugin = std::make_unique<TestPluginNVGPU>(m_native_server, m_gpu_loop);
  // All callback state is initialized before the plug-in starts the GPU loop.
  m_scenario = scenario;
  m_plugin_to_exit = m_plugin.get();
  s_active_test = this;
  GPUPluginBreakpointHitArgs args("nvgpu");
  args.breakpoint.name_info = GPUBreakpointByName{
      TEST_DEBUGGER_API_LIBRARY, "cudbgReportAttachProcedureFinished"};
  for (llvm::StringLiteral name : CUDADebuggerAPI::GetLateAttachSymbolNames()) {
    const addr_t address = name == "cudbgInitiateDebuggerAttachProcedureFd"
                               ? s_attach_fd_address
                               : 1;
    args.symbol_values.push_back({name.str(), address});
  }
  m_plugin->SetRequestedSymbols(args.symbol_values);
  args.symbol_values.push_back({"cudbgResumeForAttachDetach", 1});
  args.symbol_values.push_back({"cudbgIpcFlag", 1});
  llvm::Expected<GPUPluginBreakpointHitResponse> response =
      m_plugin->BreakpointWasHit(args);
  ASSERT_THAT_EXPECTED(response, llvm::Succeeded());
  ASSERT_TRUE(response->actions.connect_info);

  m_client.SetConnection(std::make_unique<ConnectionFileDescriptor>());
  m_client.SetPacketTimeout(s_packet_timeout);
  Status error;
  ASSERT_EQ(m_client.Connect(
                response->actions.connect_info->connect_url.c_str(), &error),
            eConnectionStatusSuccess)
      << error.AsCString();
  ASSERT_TRUE(m_client.HandshakeWithServer(&error)) << error.AsCString();

  Continue();
}

TEST_F(NVGPUEventDrainTest, ReportsAcknowledgementFailureBeforeSuspension) {
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue());
  ExpectDebuggerAPIFault("Failed to acknowledge CUDA Debugger API events",
                         /*expected_acks=*/1);
  // The fault replaces the stop that the device state was read for.
  EXPECT_EQ(m_acknowledgements_at_snapshot.load(), 0);
}

TEST_F(NVGPUEventDrainTest, ReportsDeviceSnapshotFailureWithoutAcknowledging) {
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue(Scenario::FailedDeviceSnapshot));
  ExpectDebuggerAPIFault("Failed to read the state of CUDA device 0. "
                         "CUDBG_ERROR_COMMUNICATION_FAILURE",
                         /*expected_acks=*/0);
}

TEST_F(NVGPUEventDrainTest, ReportsInternalErrorWithoutAcknowledging) {
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue(Scenario::InternalError));
  ExpectDebuggerAPIFault(
      "CUDA debugger API internal error: CUDBG_ERROR_COMMUNICATION_FAILURE",
      /*expected_acks=*/0);
}

TEST_F(NVGPUEventDrainTest, ReadsDevicesBeforeAcknowledgingSuspension) {
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue(Scenario::SuccessfulAck));
  const std::string stop = ReadPacket();
  ASSERT_THAT(stop, StartsWith("T"));
  // The snapshot has no active SMs, so the stop reports the fallback thread.
  const llvm::StringRef description =
      llvm::StringRef(stop).split("description:").second.split(';').first;
  EXPECT_EQ(llvm::fromHex(description), "No threads found");
  // Acknowledging lets the host threads that earlier events hold go on, and
  // one that ends the application would make the device state unreadable.
  EXPECT_EQ(m_acknowledgements_at_snapshot.load(), 0);
  JoinGPULoop();
  EXPECT_EQ(m_acknowledgements.load(), 1u);
}

TEST_F(NVGPUEventDrainTest, NativeExitTakesPrecedenceOverEventFetchError) {
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue(Scenario::ExitDuringEventFetch));
  EXPECT_THAT(ReadPacket(), StartsWith("W00"));
  EXPECT_EQ(m_acknowledgements.load(), 0u);
}

TEST_F(NVGPUEventDrainTest, StopsUsingFaultedAPIAfterNativeExit) {
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue(Scenario::ExitDuringEventFetch));
  EXPECT_THAT(ReadPacket(), StartsWith("W00"));
  // The exit takes the place of the stop for the fault, but until the exit is
  // reported, requests that the GPU server handles must not reach the API.
  ASSERT_TRUE(m_seen_before_exit.load());
  EXPECT_TRUE(m_api_faulted_before_exit.load());
}

TEST_F(NVGPUEventDrainTest, NativeExitTakesPrecedenceOverModuleLoad) {
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue(Scenario::ExitDuringCubinFetch));
  EXPECT_THAT(ReadPacket(), StartsWith("W00"));
  EXPECT_EQ(m_acknowledgements.load(), 0u);
}

TEST_F(NVGPUEventDrainTest, NativeExitTakesPrecedenceOverSuspensionStop) {
  ASSERT_NO_FATAL_FAILURE(
      ConnectAndContinue(Scenario::ExitDuringDeviceSnapshot));
  EXPECT_THAT(ReadPacket(), StartsWith("W00"));
  EXPECT_EQ(m_acknowledgements_at_snapshot.load(), 0);
  EXPECT_EQ(m_acknowledgements.load(), 0u);
}

TEST_F(NVGPUEventDrainTest, NativeExitTakesPrecedenceOverAcknowledgedStop) {
  ASSERT_NO_FATAL_FAILURE(
      ConnectAndContinue(Scenario::ExitDuringAcknowledgement));
  EXPECT_THAT(ReadPacket(), StartsWith("W00"));
  EXPECT_EQ(m_acknowledgements_at_snapshot.load(), 0);
  EXPECT_EQ(m_acknowledgements.load(), 1u);
}

TEST_F(NVGPUEventDrainTest, DrainsModuleLoadQueuedBehindStaleSuspension) {
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue(Scenario::StaleSuspension));
  // Consume the initial resume notification before queuing the interrupt.
  ASSERT_TRUE(
      m_initial_drain_complete.WaitForValueEqualTo(true, s_packet_timeout));
  ASSERT_NO_FATAL_FAILURE(Interrupt());
  ASSERT_THAT(ReadPacket(), HasSubstr("reason:dyld;"));

  ASSERT_NO_FATAL_FAILURE(Continue());
  EXPECT_THAT(ReadPacket(), HasSubstr("reason:dyld;"));
  EXPECT_EQ(m_acknowledgements.load(), 2u);
}

TEST_F(NVGPUEventDrainTest, PreservesStaleSuspensionAcrossStepCompletion) {
  m_step_end = StepEnd::CompletesAfterDyldStop;
  const std::string stop = ConnectAndStopAtWarp();
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(stop));
  ASSERT_NO_FATAL_FAILURE(Interrupt());
  ASSERT_THAT(ReadPacket(), StartsWith("T"));
  // The first lane reports the module load while the second is stepping.
  ASSERT_THAT(Request("jThreadsInfo"), HasSubstr(R"("reason":"dyld")"));

  ASSERT_NO_FATAL_FAILURE(Continue());
  ASSERT_THAT(ReadPacket(), HasSubstr("reason:trace;"));

  // The outstanding suspension resumes the devices. The next stop the client
  // sees is the program breakpoint.
  ASSERT_NO_FATAL_FAILURE(SetBreakpoint(0x1000));
  ASSERT_NO_FATAL_FAILURE(Continue());
  EXPECT_THAT(ReadPacket(), HasSubstr("reason:breakpoint;"));
  EXPECT_EQ(m_steps.load(), 1u);
  EXPECT_EQ(m_resumes.load(), 3u);
}

TEST_F(NVGPUEventDrainTest, ReportsCompletedStepAfterAcknowledging) {
  const std::string stop = ConnectAndStopAtWarp();
  ASSERT_THAT(stop, StartsWith("T"));
  const std::string thread =
      llvm::StringRef(stop).split("thread:").second.split(';').first.str();
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(stop));

  // The step leaves the warp at the driver's own breakpoint, which the
  // stepped thread does not report. The warp's other lane ran with it.
  const std::string step_stop = ReadPacket();
  ASSERT_THAT(step_stop, StartsWith("T"));
  EXPECT_THAT(step_stop, HasSubstr("thread:" + thread + ";"));
  EXPECT_THAT(step_stop, HasSubstr("reason:trace;"));
  const llvm::StringRef ran = llvm::StringRef(step_stop)
                                  .split("implicitly_resumed_threads:")
                                  .second.split(';')
                                  .first;
  EXPECT_FALSE(ran.empty());
  EXPECT_NE(ran, thread);
  // The state of the devices was read before the step was acknowledged.
  EXPECT_EQ(m_acknowledgements_at_snapshot.load(), 1);
  JoinGPULoop();
  EXPECT_EQ(m_acknowledgements.load(), 2u);
  EXPECT_EQ(m_steps.load(), 1u);
  EXPECT_EQ(m_resumes.load(), 1u);
}

TEST_F(NVGPUEventDrainTest, ReportsFailedStepAndKeepsUsingAPI) {
  m_step_result = CUDBG_ERROR_INVALID_WARP;
  const std::string stop = ConnectAndStopAtWarp();
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(stop));

  const std::string step_stop = ReadPacket();
  ASSERT_THAT(step_stop, StartsWith("T"));
  EXPECT_THAT(step_stop, HasSubstr("reason:exception;"));
  const llvm::StringRef description =
      llvm::StringRef(step_stop).split("description:").second.split(';').first;
  EXPECT_EQ(llvm::fromHex(description),
            "Failed to step warp 0 of SM 0 on device 0. "
            "CUDBG_ERROR_INVALID_WARP");

  // The devices are still suspended, and a continue resumes them.
  ASSERT_NO_FATAL_FAILURE(Continue());
  EXPECT_THAT(ReadPacket(), StartsWith("T"));
  EXPECT_EQ(m_resumes.load(), 2u);
}

TEST_F(NVGPUEventDrainTest, SuspensionEndsPendingStep) {
  m_step_end = StepEnd::HitsBreakpoint;
  const std::string stop = ConnectAndStopAtWarp();
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(stop));

  const std::string step_stop = ReadPacket();
  ASSERT_THAT(step_stop, StartsWith("T"));
  EXPECT_THAT(step_stop, Not(HasSubstr("reason:trace;")));

  // The next step is a new one.
  m_step_end = StepEnd::Completes;
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(step_stop));
  EXPECT_THAT(ReadPacket(), HasSubstr("reason:trace;"));
  EXPECT_EQ(m_steps.load(), 2u);
}

TEST_F(NVGPUEventDrainTest, StopsWhenSteppedWarpExits) {
  m_step_end = StepEnd::WarpExits;
  const std::string stop = ConnectAndStopAtWarp();
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(stop));

  // No thread is left to report the step. The thread that stands in for the
  // GPU stops with a signal, and the client, which did not step that thread,
  // learns that it ran.
  const std::string step_stop = ReadPacket();
  ASSERT_THAT(step_stop, StartsWith("T"));
  EXPECT_THAT(step_stop, HasSubstr("name:Invalid thread;"));
  EXPECT_THAT(step_stop, HasSubstr("reason:signal;"));
  EXPECT_THAT(step_stop, HasSubstr("implicitly_resumed_threads:1;"));
  EXPECT_EQ(m_steps.load(), 1u);
  EXPECT_EQ(m_resumes.load(), 1u);
}

TEST_F(NVGPUEventDrainTest, BreakpointAfterTrapEndsPendingStep) {
  m_step_end = StepEnd::HitsTrap;
  const std::string stop = ConnectAndStopAtWarp();
  // A breakpoint at each lane of the warp.
  ASSERT_NO_FATAL_FAILURE(SetBreakpoint(0xff0));
  ASSERT_NO_FATAL_FAILURE(SetBreakpoint(0x1000));
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(stop));

  // The trap is no stop of its own: the devices resume, and stop again at the
  // breakpoint. That stop ends the step, so it names the thread that the
  // client held, which takes no stop otherwise.
  const std::string step_stop = ReadPacket();
  ASSERT_THAT(step_stop, StartsWith("T"));
  EXPECT_THAT(step_stop, HasSubstr("reason:breakpoint;"));
  EXPECT_THAT(step_stop, HasSubstr("implicitly_resumed_threads:"));
  EXPECT_EQ(m_steps.load(), 1u);
  EXPECT_EQ(m_resumes.load(), 2u);
}

TEST_F(NVGPUEventDrainTest, TrapRetryReportsHeldWarpThatAdvanced) {
  m_held_warp_pc = 0x2000;
  const std::string stop = ConnectAndStopAtWarp();
  ASSERT_EQ(Request("QListThreadsInStopReply"), "OK");

  // An ordinary step runs only the first warp. Its inactive sibling is the
  // only lane the client held that the stop reports as implicitly resumed.
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(stop));
  const std::string ordinary = ReadPacket();
  ASSERT_THAT(ordinary, HasSubstr("reason:trace;"));
  auto field = [](llvm::StringRef stop, llvm::StringRef key) {
    return stop.split(key).second.split(';').first;
  };
  llvm::SmallVector<llvm::StringRef, 3> tids;
  field(ordinary, ";threads:").split(tids, ',');
  ASSERT_EQ(tids.size(), 3u);
  EXPECT_EQ(field(ordinary, ";implicitly_resumed_threads:"), tids[0]);
  EXPECT_EQ(field(ordinary, ";thread-pcs:").rsplit(',').second,
            "0000000000002000");

  m_step_end = StepEnd::HitsTrap;
  ASSERT_NO_FATAL_FAILURE(SetBreakpoint(0x1000));
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(ordinary));
  const std::string retry = ReadPacket();
  ASSERT_THAT(retry, HasSubstr("reason:breakpoint;"));
  // The second warp advanced during the retry without hitting a breakpoint.
  EXPECT_EQ(field(retry, ";thread-pcs:").rsplit(',').second,
            "0000000000002010");
  const std::string held_stop = Request("qThreadStopInfo" + tids[2].str());
  ASSERT_THAT(held_stop, StartsWith("T00"));
  EXPECT_THAT(held_stop, Not(HasSubstr(";reason:")));
  llvm::SmallVector<llvm::StringRef, 2> resumed;
  field(retry, ";implicitly_resumed_threads:").split(resumed, ',');
  EXPECT_THAT(resumed, testing::UnorderedElementsAre(tids[0], tids[2]));
  EXPECT_EQ(m_resumes.load(), 2u);
}

TEST_F(NVGPUEventDrainTest, ContinuesWhenDriverCannotStep) {
  m_has_warp = true;
  m_api_revision = 170;
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue(Scenario::SuccessfulAck));
  const std::string stop = ReadPacket();
  ASSERT_NO_FATAL_FAILURE(StepStoppedThread(stop));

  // The step runs every thread, including those that the client held.
  const std::string next_stop = ReadPacket();
  ASSERT_THAT(next_stop, StartsWith("T"));
  EXPECT_THAT(next_stop, HasSubstr("implicitly_resumed_threads:"));
  EXPECT_EQ(m_steps.load(), 0u);
  EXPECT_EQ(m_resumes.load(), 2u);
}

class NVGPUGlobalContinueTest : public NVGPUEventDrainTest,
                                public testing::WithParamInterface<uint32_t> {};

// A continue must leave the breakpoint installed even when the driver can
// single-step the warp that hit it.
INSTANTIATE_TEST_SUITE_P(APIRevision, NVGPUGlobalContinueTest,
                         testing::Values(0u, 171u));

TEST_P(NVGPUGlobalContinueTest, PreservesSharedBreakpoint) {
  m_api_revision = GetParam();
  m_has_warp = true;
  m_held_warp_pc = 0xff0;
  ASSERT_NO_FATAL_FAILURE(ConnectAndContinue(Scenario::SharedBreakpoint));
  ASSERT_NO_FATAL_FAILURE(Interrupt());
  ASSERT_THAT(ReadPacket(), HasSubstr("reason:signal;"));
  const std::vector<std::string> tids = ListThreads();
  ASSERT_EQ(tids.size(), 3u);
  EXPECT_EQ(m_suspends.load(), 1u);
  EXPECT_EQ(m_resumes.load(), 1u);

  // The interrupt left device 0's active lane at an unexecuted instruction.
  ASSERT_NO_FATAL_FAILURE(SetBreakpoint(0x1000));
  const std::string first = Request("vCont;c");
  ASSERT_THAT(first, HasSubstr("reason:breakpoint;"));
  EXPECT_THAT(first, HasSubstr("thread:" + tids[1] + ";"));
  EXPECT_EQ(m_resumes.load(), 2u);

  const std::string second = Request("vCont;c");
  ASSERT_THAT(second, HasSubstr("reason:breakpoint;"));
  EXPECT_THAT(second, HasSubstr("thread:" + tids[2] + ";"));
  JoinGPULoop();
  EXPECT_EQ(m_resumes.load(), 3u);
  EXPECT_EQ(m_suspends.load(), 1u);
  EXPECT_EQ(m_steps.load(), 0u);
  EXPECT_THAT(m_breakpoint_sets,
              testing::UnorderedElementsAre(testing::Pair(0u, 0x1000u),
                                            testing::Pair(1u, 0x1000u)));
}

TEST_F(NVGPUEventDrainTest, ContinueReportsHeldThreadsAsResumed) {
  m_held_warp_pc = 0x2000;
  ASSERT_THAT(ConnectAndStopAtWarp(), StartsWith("T"));
  // The two lanes of the first device's warp, then the second device's lane.
  const std::vector<std::string> tids = ListThreads();
  ASSERT_EQ(tids.size(), 3u);
  ASSERT_NO_FATAL_FAILURE(SetBreakpoint(0x1000));

  // Every device runs, and the first device's active lane, which the client
  // held, hits the breakpoint. The client takes that stop only if the stop
  // lists the lane as implicitly resumed.
  ASSERT_NO_FATAL_FAILURE(ContinueThread(tids[2]));
  const std::string stop = ReadPacket();
  ASSERT_THAT(stop, StartsWith("T"));
  EXPECT_THAT(stop, HasSubstr("thread:" + tids[1] + ";"));
  EXPECT_THAT(stop, HasSubstr("reason:breakpoint;"));
  EXPECT_THAT(ImplicitlyResumedThreads(stop),
              testing::UnorderedElementsAre(tids[0], tids[1]));
  EXPECT_EQ(m_steps.load(), 0u);
  EXPECT_EQ(m_resumes.load(), 2u);
}

TEST_F(NVGPUEventDrainTest, ContinueOfEveryThreadReportsNoneAsResumed) {
  m_held_warp_pc = 0x2000;
  ASSERT_THAT(ConnectAndStopAtWarp(), StartsWith("T"));
  const std::vector<std::string> tids = ListThreads();
  ASSERT_EQ(tids.size(), 3u);
  ASSERT_NO_FATAL_FAILURE(ContinueThread(tids[2]));
  ASSERT_THAT(ImplicitlyResumedThreads(ReadPacket()), testing::SizeIs(2));

  // A continue of every thread holds none, so its stop lists none, not even
  // the threads that the last continue held.
  const std::string stop = Request("vCont;c");
  ASSERT_THAT(stop, StartsWith("T"));
  EXPECT_THAT(stop, Not(HasSubstr("implicitly_resumed_threads:")));
  EXPECT_EQ(m_resumes.load(), 3u);
}

TEST_F(NVGPUEventDrainTest, ContinueReportsHeldThreadsAsResumedOverDyldStop) {
  m_held_warp_pc = 0x2000;
  ASSERT_THAT(ConnectAndStopAtWarp(), StartsWith("T"));
  const std::vector<std::string> tids = ListThreads();
  ASSERT_EQ(tids.size(), 3u);
  ASSERT_NO_FATAL_FAILURE(SetBreakpoint(0x1000));

  // The dyld stop leaves the devices running. The first published thread,
  // which the client held, reports the module load.
  m_module_load_on_resume = true;
  ASSERT_NO_FATAL_FAILURE(ContinueThread(tids[2]));
  const std::string dyld_stop = ReadPacket();
  ASSERT_THAT(dyld_stop, StartsWith("T"));
  ASSERT_THAT(Request("qThreadStopInfo" + tids[0]), HasSubstr("reason:dyld;"));
  EXPECT_THAT(ImplicitlyResumedThreads(dyld_stop),
              testing::UnorderedElementsAre(tids[0], tids[1]));

  // Continuing from the dyld stop holds the same threads while the devices
  // run on to the breakpoint.
  ASSERT_NO_FATAL_FAILURE(ContinueThread(tids[2]));
  const std::string stop = ReadPacket();
  ASSERT_THAT(stop, HasSubstr("reason:breakpoint;"));
  EXPECT_THAT(ImplicitlyResumedThreads(stop),
              testing::UnorderedElementsAre(tids[0], tids[1]));
  EXPECT_EQ(m_resumes.load(), 2u);
}

} // namespace
