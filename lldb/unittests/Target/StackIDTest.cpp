//===-- StackIDTest.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/StackID.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "TestingSupport/SubsystemRAII.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;

namespace {
class DummyProcess : public Process {
public:
  DummyProcess(TargetSP target_sp, ListenerSP listener_sp)
      : Process(target_sp, listener_sp) {}
  bool CanDebug(TargetSP, bool) override { return true; }
  Status DoDestroy() override { return {}; }
  void RefreshStateAfterStop() override {}
  size_t DoReadMemory(const ProcessAddress &, void *, size_t,
                      Status &) override {
    return 0;
  }
  bool DoUpdateThreadList(ThreadList &, ThreadList &) override { return false; }
  llvm::StringRef GetPluginName() override { return "Dummy"; }
  CFAComparison CompareCFAs(const StackID &, const StackID &) override {
    return m_opinion;
  }

  CFAComparison m_opinion = CFAComparison::NoOpinion;
};

class StackIDTest : public ::testing::Test {
  SubsystemRAII<FileSystem, HostInfo, platform_linux::PlatformLinux> subsystems;

public:
  void SetUp() override {
    ArchSpec arch("x86_64-pc-linux");
    Platform::SetHostPlatform(
        platform_linux::PlatformLinux::CreateInstance(true, &arch));
    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);
    TargetSP target_sp;
    PlatformSP platform_sp;
    ASSERT_TRUE(m_debugger_sp->GetTargetList()
                    .CreateTarget(*m_debugger_sp, "", arch, eLoadDependentsNo,
                                  platform_sp, target_sp)
                    .Success());
    m_process_sp = std::make_shared<DummyProcess>(
        target_sp, Listener::MakeListener("dummy"));
  }

protected:
  DebuggerSP m_debugger_sp;
  std::shared_ptr<DummyProcess> m_process_sp;
};
} // namespace

TEST_F(StackIDTest, FramesAreOrderedByCFA) {
  StackID younger(0x1000, 0x7f00, nullptr, nullptr);
  StackID older(0x1000, 0x7f10, nullptr, nullptr);
  EXPECT_TRUE(younger.IsYoungerThan(older, *m_process_sp));
  EXPECT_FALSE(older.IsYoungerThan(younger, *m_process_sp));
}

TEST_F(StackIDTest, EqualCFAsDoNotOrderFrames) {
  StackID first(0x1000, 0x7f00, nullptr, nullptr);
  StackID second(0x2000, 0x7f00, nullptr, nullptr);
  EXPECT_NE(first, second);
  EXPECT_FALSE(first.IsYoungerThan(second, *m_process_sp));
  EXPECT_FALSE(second.IsYoungerThan(first, *m_process_sp));
}

TEST_F(StackIDTest, ProcessOrdersCFAs) {
  StackID younger(0x1000, 0x7f00, nullptr, nullptr);
  StackID older(0x1000, 0x7f10, nullptr, nullptr);
  // Without an opinion from the process, the stack is assumed to grow down.
  EXPECT_TRUE(younger.IsYoungerThan(older, *m_process_sp));

  m_process_sp->m_opinion = CFAComparison::Older;
  EXPECT_FALSE(younger.IsYoungerThan(older, *m_process_sp));
}

TEST_F(StackIDTest, CFAKeepsItsAddressSpace) {
  StackID id(0x1000, ProcessAddress(0x7f00, 1), nullptr, m_process_sp.get());
  EXPECT_EQ(id.GetCallFrameAddressWithoutMetadata(), 0x7f00u);
  EXPECT_EQ(id.GetCallFrameAddressWithMetadata(), 0x7f00u);
  EXPECT_EQ(id.GetCallFrameAddressSpace(), 1u);

  // Frames are still compared and ordered by the value of their CFA.
  StackID same_value(0x1000, 0x7f00, nullptr, m_process_sp.get());
  EXPECT_EQ(same_value.GetCallFrameAddressSpace(),
            (lldb::addr_space_t)LLDB_DEFAULT_ADDRESS_SPACE_ID);
  EXPECT_EQ(id, same_value);
  StackID older(0x1000, 0x7f10, nullptr, m_process_sp.get());
  EXPECT_TRUE(id.IsYoungerThan(older, *m_process_sp));
  EXPECT_FALSE(older.IsYoungerThan(id, *m_process_sp));
}
