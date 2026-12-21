//===-- ProcessGDBRemoteTest.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Process/gdb-remote/ProcessGDBRemote.h"
#include "Plugins/Architecture/AMDGPU/ArchitectureAMDGPU.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "TestingSupport/SubsystemRAII.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/StackID.h"
#include "lldb/Target/Target.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_gdb_remote;

namespace {
class ProcessGDBRemoteTest : public ::testing::Test {
  SubsystemRAII<FileSystem, HostInfo, platform_linux::PlatformLinux> subsystems;

public:
  void SetUp() override {
    ArchSpec arch("x86_64-pc-linux");
    Platform::SetHostPlatform(
        platform_linux::PlatformLinux::CreateInstance(true, &arch));
    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);
  }

protected:
  void CreateProcess(llvm::StringRef triple) {
    ArchSpec arch(triple);
    ASSERT_TRUE(arch.IsValid());
    PlatformSP platform_sp;
    ASSERT_TRUE(m_debugger_sp->GetTargetList()
                    .CreateTarget(*m_debugger_sp, "", arch, eLoadDependentsNo,
                                  platform_sp, m_target_sp)
                    .Success());
    ASSERT_EQ(arch.GetMachine(), m_target_sp->GetArchitecture().GetMachine());
    m_process_sp = ProcessGDBRemote::CreateInstance(
        m_target_sp, Listener::MakeListener("gdb-remote-test"), nullptr, true);
  }

  DebuggerSP m_debugger_sp;
  TargetSP m_target_sp;
  ProcessSP m_process_sp;
};

class ProcessGDBRemoteAMDGPUTest : public ProcessGDBRemoteTest {
  SubsystemRAII<ArchitectureAMDGPU> architecture;
};
} // namespace

TEST_F(ProcessGDBRemoteAMDGPUTest, AMDGPUFramesGrowUp) {
  CreateProcess("amdgcn-amd-amdhsa--gfx90a");
  ASSERT_TRUE(m_process_sp);
  StackID kernel(0x1000, 0, nullptr, nullptr);
  StackID caller(0x2000, 0xc00, nullptr, nullptr);
  StackID leaf(0x3000, 0x1400, nullptr, nullptr);

  EXPECT_EQ(CFAComparison::Younger, m_process_sp->CompareCFAs(caller, kernel));
  EXPECT_EQ(CFAComparison::Younger, m_process_sp->CompareCFAs(leaf, caller));
  EXPECT_EQ(CFAComparison::Younger, m_process_sp->CompareCFAs(leaf, kernel));
  EXPECT_EQ(CFAComparison::Older, m_process_sp->CompareCFAs(kernel, caller));
  EXPECT_EQ(CFAComparison::Older, m_process_sp->CompareCFAs(caller, leaf));
  EXPECT_EQ(CFAComparison::Older, m_process_sp->CompareCFAs(kernel, leaf));
  EXPECT_TRUE(caller.IsYoungerThan(kernel, *m_process_sp));
  EXPECT_TRUE(leaf.IsYoungerThan(caller, *m_process_sp));
  EXPECT_TRUE(leaf.IsYoungerThan(kernel, *m_process_sp));
  EXPECT_FALSE(kernel.IsYoungerThan(caller, *m_process_sp));
  EXPECT_FALSE(caller.IsYoungerThan(leaf, *m_process_sp));
  EXPECT_FALSE(kernel.IsYoungerThan(leaf, *m_process_sp));
}

TEST_F(ProcessGDBRemoteAMDGPUTest, AMDGPUEqualCFAsUseDefaultComparison) {
  CreateProcess("amdgcn-amd-amdhsa--gfx90a");
  ASSERT_TRUE(m_process_sp);
  StackID first(0x1000, 0xc00, nullptr, nullptr);
  StackID second(0x2000, 0xc00, nullptr, nullptr);

  EXPECT_EQ(CFAComparison::NoOpinion, m_process_sp->CompareCFAs(first, second));
  EXPECT_EQ(CFAComparison::NoOpinion, m_process_sp->CompareCFAs(second, first));
  EXPECT_NE(first, second);
  EXPECT_FALSE(first.IsYoungerThan(second, *m_process_sp));
  EXPECT_FALSE(second.IsYoungerThan(first, *m_process_sp));
}

TEST_F(ProcessGDBRemoteAMDGPUTest, AMDGPUInvalidCFAsUseDefaultComparison) {
  CreateProcess("amdgcn-amd-amdhsa--gfx90a");
  ASSERT_TRUE(m_process_sp);
  StackID kernel(0x1000, 0, nullptr, nullptr);
  StackID invalid(0x2000, LLDB_INVALID_ADDRESS, nullptr, nullptr);

  EXPECT_EQ(CFAComparison::NoOpinion,
            m_process_sp->CompareCFAs(kernel, invalid));
  EXPECT_EQ(CFAComparison::NoOpinion,
            m_process_sp->CompareCFAs(invalid, kernel));
  EXPECT_EQ(CFAComparison::NoOpinion,
            m_process_sp->CompareCFAs(invalid, invalid));
  EXPECT_TRUE(kernel.IsYoungerThan(invalid, *m_process_sp));
  EXPECT_FALSE(invalid.IsYoungerThan(kernel, *m_process_sp));
}

TEST_F(ProcessGDBRemoteTest, MissingArchitecturePluginKeepsDefaultOrdering) {
  CreateProcess("amdgcn-amd-amdhsa--gfx90a");
  ASSERT_TRUE(m_process_sp);
  ASSERT_EQ(nullptr, m_target_sp->GetArchitecturePlugin());
  StackID low(0x1000, 0, nullptr, nullptr);
  StackID high(0x2000, 0xc00, nullptr, nullptr);

  EXPECT_EQ(CFAComparison::NoOpinion, m_process_sp->CompareCFAs(high, low));
  EXPECT_TRUE(low.IsYoungerThan(high, *m_process_sp));
  EXPECT_FALSE(high.IsYoungerThan(low, *m_process_sp));
}

TEST_F(ProcessGDBRemoteTest, CPUFramesKeepDownwardOrdering) {
  CreateProcess("x86_64-pc-linux");
  ASSERT_TRUE(m_process_sp);
  StackID younger(0x1000, 0x7f00, nullptr, nullptr);
  StackID older(0x2000, 0x7f10, nullptr, nullptr);

  EXPECT_EQ(CFAComparison::NoOpinion,
            m_process_sp->CompareCFAs(younger, older));
  EXPECT_EQ(CFAComparison::NoOpinion,
            m_process_sp->CompareCFAs(older, younger));
  EXPECT_TRUE(younger.IsYoungerThan(older, *m_process_sp));
  EXPECT_FALSE(older.IsYoungerThan(younger, *m_process_sp));
}
