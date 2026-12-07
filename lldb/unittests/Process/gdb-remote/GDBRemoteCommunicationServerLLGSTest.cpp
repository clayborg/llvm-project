//===-- GDBRemoteCommunicationServerLLGSTest.cpp --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Process/gdb-remote/GDBRemoteCommunicationServerLLGS.h"
#include "GDBRemoteTestUtils.h"
#include "Plugins/Process/gdb-remote/LLDBServerPlugin.h"
#include "TestingSupport/Host/NativeProcessTestUtils.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_gdb_remote;

namespace {
class StoppedProcess : public MockProcess<NativeProcessProtocol> {
public:
  StoppedProcess(NativeDelegate &delegate, lldb::pid_t pid)
      : MockProcess(delegate, ArchSpec(), pid) {
    SetState(eStateStopped, /*notify_delegates=*/false);
  }
};

class TestProcessManager : public NativeProcessProtocol::Manager {
public:
  TestProcessManager(MainLoop &loop,
                     NativeProcessProtocol::Extension extensions)
      : Manager(loop), m_extensions(extensions) {}

  llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
  Launch(ProcessLaunchInfo &,
         NativeProcessProtocol::NativeDelegate &) override {
    return llvm::createStringError("unexpected launch");
  }

  llvm::Expected<std::unique_ptr<NativeProcessProtocol>>
  Attach(lldb::pid_t pid,
         NativeProcessProtocol::NativeDelegate &delegate) override {
    return std::make_unique<StoppedProcess>(delegate, pid);
  }

  NativeProcessProtocol::Extension GetSupportedExtensions() const override {
    return m_extensions;
  }

private:
  NativeProcessProtocol::Extension m_extensions;
};

class TestServer : public GDBRemoteCommunicationServerLLGS {
public:
  TestServer(MainLoop &loop, TestProcessManager &manager)
      : GDBRemoteCommunicationServerLLGS(loop, manager, "TestServer") {
    m_send_acks = false;
  }

  using GDBRemoteCommunicationServerLLGS::Handle_C;
  using GDBRemoteCommunicationServerLLGS::Handle_c;
  using GDBRemoteCommunicationServerLLGS::Handle_qEcho;
  using GDBRemoteCommunicationServerLLGS::Handle_QNonStop;
  using GDBRemoteCommunicationServerLLGS::Handle_stop_reason;
  using GDBRemoteCommunicationServerLLGS::Handle_vCont;
  using GDBRemoteCommunicationServerLLGS::Handle_vCont_actions;
  using GDBRemoteCommunicationServerLLGS::Handle_vStopped;
};
} // namespace

TEST_F(GDBRemoteTest, AdvertisesVContActionsBeforeInferiorExists) {
  using Extension = NativeProcessProtocol::Extension;
  for (const auto &[extensions, expected] :
       {std::pair(Extension{}, "$vCont;c;C;s;S;t#"),
        std::pair(Extension::resume_until_active, "$vCont;c;C;s;S;t;v#")}) {
    MainLoop loop;
    TestProcessManager manager(loop, extensions);
    std::vector<std::string> replies;
    TestServer server(loop, manager);
    server.SetConnection(std::make_unique<MockConnection>(replies));
    ASSERT_EQ(server.GetCurrentProcess(), nullptr);

    StringExtractorGDBRemote query("vCont?");
    EXPECT_EQ(server.Handle_vCont_actions(query),
              GDBRemoteCommunication::PacketResult::Success);
    EXPECT_THAT(replies, testing::ElementsAre(testing::StartsWith(expected)));
  }
}

TEST_F(GDBRemoteTest, DefersExitOfStoppedProcessUntilContinueOrStopStatus) {
  using PacketResult = GDBRemoteCommunication::PacketResult;
  for (const auto &[request, handler] :
       {std::pair("c", &TestServer::Handle_c),
        std::pair("C05", &TestServer::Handle_C),
        std::pair("vCont;c", &TestServer::Handle_vCont),
        std::pair("vCont;v:p1.1", &TestServer::Handle_vCont),
        std::pair("?", &TestServer::Handle_stop_reason)}) {
    SCOPED_TRACE(request);
    MainLoop loop;
    TestProcessManager manager(
        loop, NativeProcessProtocol::Extension::resume_until_active);
    std::vector<std::string> replies;
    TestServer server(loop, manager);
    server.SetConnection(std::make_unique<MockConnection>(replies));
    ASSERT_TRUE(server.AttachToProcess(1).Success());

    // The previous resume has already completed with a stop reply.
    server.FinishOnProcessExit(*server.GetCurrentProcess(),
                               WaitStatus(WaitStatus::Exit, 42));
    ASSERT_THAT(replies, testing::IsEmpty());
    StringExtractorGDBRemote echo("qEcho:12345");
    ASSERT_EQ(server.Handle_qEcho(echo), PacketResult::Success);
    ASSERT_THAT(replies, testing::ElementsAre("$qEcho:12345#29"));

    StringExtractorGDBRemote packet(request);
    EXPECT_EQ((server.*handler)(packet), PacketResult::Success);
    EXPECT_THAT(replies, testing::ElementsAre("$qEcho:12345#29", "$W2a#ea"));
    EXPECT_EQ(server.GetCurrentProcess(), nullptr);
  }
}

TEST_F(GDBRemoteTest, ReportsDeferredExitWhenEnablingNonStop) {
  class TestLoop : public MainLoop {
  public:
    using MainLoop::ProcessCallbacks;
    bool TerminationRequested() const { return m_terminate_request; }
  };
  using PacketResult = GDBRemoteCommunication::PacketResult;
  // The client can acknowledge the exit before or after LLGS has removed
  // the process from its list on the next pass through the main loop.
  for (bool ack_before_cleanup : {false, true}) {
    SCOPED_TRACE(ack_before_cleanup);
    TestLoop loop;
    TestProcessManager manager(loop, {});
    std::vector<std::string> replies;
    TestServer server(loop, manager);
    server.SetConnection(std::make_unique<MockConnection>(replies));
    ASSERT_TRUE(server.AttachToProcess(1).Success());
    server.FinishOnProcessExit(*server.GetCurrentProcess(),
                               WaitStatus(WaitStatus::Exit, 42));
    ASSERT_THAT(replies, testing::IsEmpty());

    StringExtractorGDBRemote enable("QNonStop:1");
    ASSERT_EQ(server.Handle_QNonStop(enable), PacketResult::Success);
    ASSERT_THAT(replies, testing::ElementsAre(
                             "$OK#9a", testing::StartsWith("%Stop:W2a#")));
    if (!ack_before_cleanup)
      loop.ProcessCallbacks();
    EXPECT_FALSE(loop.TerminationRequested());

    StringExtractorGDBRemote status("?");
    ASSERT_EQ(server.Handle_stop_reason(status), PacketResult::Success);
    EXPECT_EQ(replies.back(), "$W2a#ea");
    StringExtractorGDBRemote ack("vStopped");
    ASSERT_EQ(server.Handle_vStopped(ack), PacketResult::Success);
    EXPECT_EQ(replies.back(), "$OK#9a");
    loop.ProcessCallbacks();
    EXPECT_TRUE(loop.TerminationRequested());
  }
}

TEST(GDBRemoteCommunicationServerLLGSTest, LLGSArgToURL) {
  // LLGS new-style URLs should be passed through (indepenently of
  // --reverse-connect)
  EXPECT_EQ(LLGSArgToURL("listen://127.0.0.1:1234", false),
            "listen://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("listen://127.0.0.1:1234", true),
            "listen://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("connect://127.0.0.1:1234", false),
            "connect://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("connect://127.0.0.1:1234", true),
            "connect://127.0.0.1:1234");

  // LLGS legacy listen URLs should be converted if !reverse_connect
  EXPECT_EQ(LLGSArgToURL("tcp://127.0.0.1:1234", false),
            "listen://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("unix:///tmp/foo", false), "unix-accept:///tmp/foo");
  EXPECT_EQ(LLGSArgToURL("unix-abstract://foo", false),
            "unix-abstract-accept://foo");

  // LLGS listen host:port pairs should be converted to listen://
  EXPECT_EQ(LLGSArgToURL("127.0.0.1:1234", false), "listen://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("[::1]:1234", false), "listen://[::1]:1234");
  EXPECT_EQ(LLGSArgToURL("[[::1]:1234]", false), "listen://[[::1]:1234]");
  EXPECT_EQ(LLGSArgToURL("localhost:1234", false), "listen://localhost:1234");
  EXPECT_EQ(LLGSArgToURL("*:1234", false), "listen://*:1234");

  // LLGS listen :port special-case should be converted to listen://
  EXPECT_EQ(LLGSArgToURL(":1234", false), "listen://localhost:1234");

  // LLGS listen UNIX sockets should be converted to unix-accept://
  EXPECT_EQ(LLGSArgToURL("/tmp/foo", false), "unix-accept:///tmp/foo");
  EXPECT_EQ(LLGSArgToURL("127.0.0.1", false), "unix-accept://127.0.0.1");
  EXPECT_EQ(LLGSArgToURL("[::1]", false), "unix-accept://[::1]");
  EXPECT_EQ(LLGSArgToURL("localhost", false), "unix-accept://localhost");
  EXPECT_EQ(LLGSArgToURL(":frobnicate", false), "unix-accept://:frobnicate");

  // LLGS reverse connect host:port pairs should be converted to connect://
  EXPECT_EQ(LLGSArgToURL("127.0.0.1:1234", true), "connect://127.0.0.1:1234");
  EXPECT_EQ(LLGSArgToURL("[::1]:1234", true), "connect://[::1]:1234");
  EXPECT_EQ(LLGSArgToURL("[[::1]:1234]", true), "connect://[[::1]:1234]");
  EXPECT_EQ(LLGSArgToURL("localhost:1234", true), "connect://localhost:1234");

  // with LLGS reverse connect, anything else goes as unix-connect://
  EXPECT_EQ(LLGSArgToURL("/tmp/foo", true), "unix-connect:///tmp/foo");
  EXPECT_EQ(LLGSArgToURL("127.0.0.1", true), "unix-connect://127.0.0.1");
  EXPECT_EQ(LLGSArgToURL("[::1]", true), "unix-connect://[::1]");
  EXPECT_EQ(LLGSArgToURL("localhost", true), "unix-connect://localhost");
  EXPECT_EQ(LLGSArgToURL(":frobnicate", true), "unix-connect://:frobnicate");
}
