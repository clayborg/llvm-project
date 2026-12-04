//===-- TargetModuleUnloadTest.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Address.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/Section.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/Platform.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/TargetList.h"
#include "lldb/Utility/ArchSpec.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::platform_linux;

namespace {

class TargetModuleUnloadTest : public ::testing::Test {
public:
  void SetUp() override {
    ArchSpec arch("x86_64-pc-linux");
    Platform::SetHostPlatform(PlatformLinux::CreateInstance(true, &arch));

    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);

    PlatformSP platform_sp;
    Status error = m_debugger_sp->GetTargetList().CreateTarget(
        *m_debugger_sp, "", arch, eLoadDependentsNo, platform_sp, m_target_sp);
    ASSERT_TRUE(error.Success()) << error.AsCString();
    ASSERT_TRUE(m_target_sp);
  }

  void TearDown() override { Platform::SetHostPlatform(PlatformSP()); }

  ModuleSP AddModule(const char *input_file) {
    ModuleSP module_sp = std::make_shared<Module>(
        ModuleSpec(FileSpec(GetInputFilePath(input_file))));
    EXPECT_NE(module_sp->GetObjectFile(), nullptr);
    m_target_sp->GetImages().Append(module_sp, /*notify=*/false);
    return module_sp;
  }

  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF, PlatformLinux>
      m_subsystems;
  DebuggerSP m_debugger_sp;
  TargetSP m_target_sp;
};

} // namespace

TEST_F(TargetModuleUnloadTest, RemovingModuleUnloadsNestedSections) {
  ModuleSP module_sp = AddModule("TestModule.so");
  // ".text" is a child of the "PT_LOAD[0]" segment. Load it by itself, as a
  // GPU dynamic loader can.
  SectionList *sections = module_sp->GetSectionList();
  ASSERT_NE(sections, nullptr);
  SectionSP text_sp = sections->FindSectionByName(ConstString(".text"));
  ASSERT_TRUE(text_sp);
  ASSERT_TRUE(text_sp->GetParent());
  const addr_t load_addr = 0x10000;
  ASSERT_TRUE(m_target_sp->SetSectionLoadAddress(text_sp, load_addr));

  m_target_sp->GetImages().Remove(module_sp);

  Address resolved;
  EXPECT_FALSE(m_target_sp->ResolveLoadAddress(load_addr, resolved));
  EXPECT_EQ(m_target_sp->GetSectionLoadAddress(text_sp), LLDB_INVALID_ADDRESS);
}
