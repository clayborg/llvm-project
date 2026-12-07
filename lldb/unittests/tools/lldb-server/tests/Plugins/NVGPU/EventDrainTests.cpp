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
#include <string>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::lldb_server;
using process_gdb_remote::GDBRemoteCommunication;
using process_gdb_remote::GDBRemoteCommunicationServerLLGS;
using testing::HasSubstr;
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
    FailedDeviceSnapshot,
    InternalError,
    ExitDuringEventFetch,
    ExitDuringCubinFetch,
    ExitDuringDeviceSnapshot,
    ExitDuringAcknowledgement,
    StaleSuspension
  };

  void ConnectAndContinue(Scenario scenario = Scenario::FailedAck);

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

private:
  static CUDBGAPI_st MakeDebuggerAPI();

  static inline NVGPUEventDrainTest *s_active_test = nullptr;
  // The GPU loop owns the queue and notifier after the plug-in connects.
  std::deque<CUDBGEvent> m_events;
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
                            scenario == Scenario::FailedDeviceSnapshot ||
                            scenario == Scenario::ExitDuringDeviceSnapshot ||
                            scenario == Scenario::ExitDuringAcknowledgement;
    *count = has_device ? 1 : 0;
    return CUDBG_SUCCESS;
  };
  api.getNumSMs = [](uint32_t, uint32_t *count) {
    *count = 1;
    return CUDBG_SUCCESS;
  };
  api.getNumWarps = api.getNumSMs;
  api.getNumLanes = api.getNumSMs;
  api.getDeviceInfoSizes = [](uint32_t, CUDBGDeviceInfoSizes *sizes) {
    *sizes = {};
    sizes->deviceInfoSize = sizeof(CUDBGDeviceInfo);
    sizes->deviceInfoAttributeSizes[CUDBG_DEVICE_ATTRIBUTE_SM_ACTIVE_MASK] = 1;
    sizes->requiredBufferSize = sizeof(CUDBGDeviceInfo) + 1;
    return CUDBG_SUCCESS;
  };
  api.getDeviceInfo = [](uint32_t, CUDBGDeviceInfoQueryType_t query,
                         void *buffer, uint32_t size, uint32_t *length) {
    NVGPUEventDrainTest &test = *s_active_test;
    if (test.m_scenario == Scenario::FailedDeviceSnapshot)
      return CUDBG_ERROR_COMMUNICATION_FAILURE;
    DataEncoder encoded;
    encoded.AppendU32(query);
    encoded.AppendU32(1u << CUDBG_DEVICE_ATTRIBUTE_SM_ACTIVE_MASK);
    encoded.AppendU8(0); // The only SM is inactive.
    DataExtractor data(encoded.GetData().data(), encoded.GetByteSize(),
                       encoded.GetByteOrder(), encoded.GetAddressByteSize());
    *length = data.CopyData(0, size, buffer);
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
  api.resumeAllDevices = [] {
    NVGPUEventDrainTest &test = *s_active_test;
    if (test.m_scenario == Scenario::InternalError) {
      CUDBGEvent event{};
      event.kind = CUDBG_EVENT_INTERNAL_ERROR;
      event.cases.internalError.errorType = CUDBG_ERROR_COMMUNICATION_FAILURE;
      test.m_events.push_back(event);
    } else if (test.m_scenario == Scenario::ExitDuringCubinFetch) {
      test.m_events.push_back(MakeElfLoadedEvent(1));
    } else if (test.m_scenario != Scenario::StaleSuspension) {
      test.m_events.push_back(MakeSuspendedEvent(1));
    }
    return CUDBG_SUCCESS;
  };
  api.suspendAllDevices = [](uint32_t non_blocking) {
    EXPECT_EQ(non_blocking, 1u);
    NVGPUEventDrainTest &test = *s_active_test;
    test.m_events.push_back(MakeElfLoadedEvent(1));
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

} // namespace
