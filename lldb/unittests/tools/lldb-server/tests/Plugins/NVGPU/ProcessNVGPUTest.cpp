//===-- ProcessNVGPUTest.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProcessNVGPU.h"
#include "TestingSupport/Host/NativeProcessTestUtils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb_private::lldb_server;

namespace {
class TestProcessNVGPU : public ProcessNVGPU {
public:
  using NativeProcessProtocol::SetState;
  using ProcessNVGPU::ProcessNVGPU;
};

/// A GPU process without a debugger API, as before the driver attaches: a
/// resume cannot go ahead and has to stop again.
class ProcessNVGPUTest : public testing::Test {
protected:
  void SetUp() override {
    EXPECT_CALL(m_delegate, InitializeDelegate(_));
    m_process = std::make_unique<TestProcessNVGPU>(/*pid=*/1, m_delegate);
    m_process->SetDeferredStopNotifier([this] { ++m_notified; });
  }

  void Resume() {
    EXPECT_CALL(m_delegate,
                ProcessStateChanged(m_process.get(), eStateRunning));
    ResumeActionList actions(eStateRunning, LLDB_INVALID_SIGNAL_NUMBER);
    EXPECT_TRUE(m_process->Resume(actions).Success());
    Mock::VerifyAndClearExpectations(&m_delegate);
  }

  StrictMock<MockDelegate> m_delegate;
  std::unique_ptr<TestProcessNVGPU> m_process;
  int m_notified = 0;
};
} // namespace

TEST_F(ProcessNVGPUTest, ResumeDefersItsStop) {
  Resume();
  EXPECT_EQ(m_notified, 1);
  EXPECT_EQ(m_process->GetState(), eStateRunning);

  EXPECT_CALL(m_delegate, ProcessStateChanged(m_process.get(), eStateStopped));
  EXPECT_TRUE(m_process->HandleDeferredStop());
  Mock::VerifyAndClearExpectations(&m_delegate);
  EXPECT_EQ(m_process->GetState(), eStateStopped);
  ThreadStopInfo stop_info;
  std::string description;
  NativeThreadProtocol *thread = m_process->GetThreadAtIndex(0);
  ASSERT_NE(thread, nullptr);
  ASSERT_TRUE(thread->GetStopReason(stop_info, description));
  EXPECT_EQ(stop_info.reason, eStopReasonException);
  EXPECT_THAT(description, HasSubstr("CUDA debugger API is not available"));

  // Make dispatch eligible again without Resume(), which queues a new stop.
  m_process->SetState(eStateRunning, /*notify_delegates=*/false);
  EXPECT_FALSE(m_process->HandleDeferredStop());
  EXPECT_EQ(m_notified, 1);
}

TEST_F(ProcessNVGPUTest, ClearDebuggerAPIDropsTheDeferredStop) {
  Resume();
  m_process->ClearDebuggerAPI();
  EXPECT_FALSE(m_process->HandleDeferredStop());
  EXPECT_EQ(m_process->GetState(), eStateRunning);
}

TEST_F(ProcessNVGPUTest, MarkDebuggerAPIFaultedReportsNoStop) {
  // A resume without the API queues a stop. A fault that comes after the
  // application exited drops it along with the API, and reports none.
  Resume();
  m_process->MarkDebuggerAPIFaulted("fault after the application exited");
  EXPECT_TRUE(m_process->HasDebuggerAPIFaulted());
  EXPECT_EQ(m_process->GetDebuggerAPI(), nullptr);
  // The strict delegate fails the test on a stop.
  EXPECT_FALSE(m_process->HandleDeferredStop());
  EXPECT_EQ(m_process->GetState(), eStateRunning);

  // A later request that needs the API fails with the fault.
  m_process->SetState(eStateStopped, /*notify_delegates=*/false);
  Resume();
  EXPECT_CALL(m_delegate, ProcessStateChanged(m_process.get(), eStateStopped));
  EXPECT_TRUE(m_process->HandleDeferredStop());
  Mock::VerifyAndClearExpectations(&m_delegate);
  ThreadStopInfo stop_info;
  std::string description;
  NativeThreadProtocol *thread = m_process->GetThreadAtIndex(0);
  ASSERT_NE(thread, nullptr);
  ASSERT_TRUE(thread->GetStopReason(stop_info, description));
  EXPECT_EQ(stop_info.reason, eStopReasonException);
  EXPECT_THAT(description, HasSubstr("fault after the application exited"));
}
