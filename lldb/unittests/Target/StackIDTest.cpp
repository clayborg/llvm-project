//===-- StackIDTest.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/StackID.h"
#include "Plugins/Architecture/AMDGPU/ArchitectureAMDGPU.h"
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
  // Create the dummy process for the requested target, independent of the host.
  void SetUp() override {
    ArchSpec host_arch("x86_64-pc-linux");
    Platform::SetHostPlatform(
        platform_linux::PlatformLinux::CreateInstance(true, &host_arch));
    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);
    TargetSP target_sp;
    PlatformSP platform_sp;
    ASSERT_TRUE(m_debugger_sp->GetTargetList()
                    .CreateTarget(*m_debugger_sp, "", m_arch, eLoadDependentsNo,
                                  platform_sp, target_sp)
                    .Success());
    ASSERT_EQ(m_arch.GetMachine(), target_sp->GetArchitecture().GetMachine());
    m_process_sp = std::make_shared<DummyProcess>(
        target_sp, Listener::MakeListener("dummy"));
  }

protected:
  ArchSpec m_arch{"x86_64-pc-linux"};
  DebuggerSP m_debugger_sp;
  std::shared_ptr<DummyProcess> m_process_sp;
};

class StackIDAMDGPUTest : public StackIDTest {
public:
  // Select a scratch-stack target without implicitly registering its plug-in.
  StackIDAMDGPUTest() { m_arch = ArchSpec("amdgcn-amd-amdhsa--gfx90a"); }
};

class StackIDUpwardTest : public StackIDAMDGPUTest {
  SubsystemRAII<ArchitectureAMDGPU> architecture;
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
  // With no process or architecture override, the stack grows down.
  EXPECT_TRUE(younger.IsYoungerThan(older, *m_process_sp));

  m_process_sp->m_opinion = CFAComparison::Older;
  EXPECT_FALSE(younger.IsYoungerThan(older, *m_process_sp));
}

TEST_F(StackIDAMDGPUTest, MissingPluginKeepsDefaultOrdering) {
  ASSERT_EQ(nullptr, m_process_sp->GetTarget().GetArchitecturePlugin());
  StackID low(0x1000, 0, nullptr, nullptr);
  StackID high(0x2000, 0xc00, nullptr, nullptr);
  EXPECT_TRUE(low.IsYoungerThan(high, *m_process_sp));
  EXPECT_FALSE(high.IsYoungerThan(low, *m_process_sp));
}

TEST_F(StackIDUpwardTest, LargerCFAIsYoungerIncludingZeroBase) {
  ASSERT_NE(nullptr, m_process_sp->GetTarget().GetArchitecturePlugin());
  StackID kernel(0x1000, 0, nullptr, nullptr);
  StackID caller(0x2000, 0xc00, nullptr, nullptr);
  StackID leaf(0x3000, 0x1400, nullptr, nullptr);
  EXPECT_TRUE(caller.IsYoungerThan(kernel, *m_process_sp));
  EXPECT_TRUE(leaf.IsYoungerThan(caller, *m_process_sp));
  EXPECT_TRUE(leaf.IsYoungerThan(kernel, *m_process_sp));
  EXPECT_FALSE(kernel.IsYoungerThan(caller, *m_process_sp));
  EXPECT_FALSE(caller.IsYoungerThan(leaf, *m_process_sp));
  EXPECT_FALSE(kernel.IsYoungerThan(leaf, *m_process_sp));
}

TEST_F(StackIDUpwardTest, ProcessTakesPrecedence) {
  StackID low(0x1000, 0, nullptr, nullptr);
  StackID high(0x2000, 0xc00, nullptr, nullptr);
  m_process_sp->m_opinion = CFAComparison::Younger;
  EXPECT_TRUE(low.IsYoungerThan(high, *m_process_sp));
  m_process_sp->m_opinion = CFAComparison::Older;
  EXPECT_FALSE(high.IsYoungerThan(low, *m_process_sp));
}

TEST_F(StackIDUpwardTest, EqualAndInvalidCFAsKeepDefaultOrdering) {
  StackID first(0x1000, 0xc00, nullptr, nullptr);
  StackID second(0x2000, 0xc00, nullptr, nullptr);
  StackID invalid(0x3000, LLDB_INVALID_ADDRESS, nullptr, nullptr);
  EXPECT_NE(first, second);
  EXPECT_FALSE(first.IsYoungerThan(second, *m_process_sp));
  EXPECT_FALSE(second.IsYoungerThan(first, *m_process_sp));
  EXPECT_TRUE(first.IsYoungerThan(invalid, *m_process_sp));
  EXPECT_FALSE(invalid.IsYoungerThan(first, *m_process_sp));
}
