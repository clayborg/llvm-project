//===-- TargetModuleUnloadTest.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/Platform.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/TargetList.h"
#include "lldb/Utility/ArchSpec.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <vector>

using namespace lldb;
using namespace lldb_private;
using testing::ElementsAre;
using testing::IsEmpty;

namespace {

class RecordingPlatform : public Platform {
public:
  struct Notification {
    Target *target;
    std::vector<ModuleSP> modules;
  };

  RecordingPlatform() : Platform(/*is_host=*/true) {}

  llvm::StringRef GetDescription() override { return "recording platform"; }
  llvm::StringRef GetPluginName() override { return "recording"; }

  std::vector<ArchSpec>
  GetSupportedArchitectures(const ArchSpec &process_host_arch) override {
    return {ArchSpec("x86_64-pc-linux")};
  }

  ProcessSP Attach(ProcessAttachInfo &attach_info, Debugger &debugger,
                   Target *target, Status &error) override {
    return {};
  }

  void CalculateTrapHandlerSymbolNames() override {}

  void ModulesDidUnload(Target &target,
                        const ModuleList &module_list) override {
    Notification &notification = m_notifications.emplace_back();
    notification.target = &target;
    for (const ModuleSP &module_sp : module_list.Modules())
      notification.modules.push_back(module_sp);
  }

  std::vector<Notification> m_notifications;
};

class TargetModuleUnloadTest : public ::testing::Test {
public:
  void SetUp() override {
    m_platform_sp = std::make_shared<RecordingPlatform>();
    Platform::SetHostPlatform(m_platform_sp);

    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);

    PlatformSP platform_sp = m_platform_sp;
    Status error = m_debugger_sp->GetTargetList().CreateTarget(
        *m_debugger_sp, "", ArchSpec("x86_64-pc-linux"), eLoadDependentsNo,
        platform_sp, m_target_sp);
    ASSERT_TRUE(error.Success()) << error.AsCString();
    ASSERT_TRUE(m_target_sp);
  }

  void TearDown() override { Platform::SetHostPlatform(PlatformSP()); }

  ModuleSP MakeModule(const char *input_file) {
    ModuleSP module_sp = std::make_shared<Module>(
        ModuleSpec(FileSpec(GetInputFilePath(input_file))));
    EXPECT_NE(module_sp->GetObjectFile(), nullptr);
    return module_sp;
  }

  ModuleSP AddModule(const char *input_file) {
    ModuleSP module_sp = MakeModule(input_file);
    m_target_sp->GetImages().Append(module_sp, /*notify=*/false);
    return module_sp;
  }

  const std::vector<RecordingPlatform::Notification> &Notifications() const {
    return m_platform_sp->m_notifications;
  }

  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF> m_subsystems;
  std::shared_ptr<RecordingPlatform> m_platform_sp;
  DebuggerSP m_debugger_sp;
  TargetSP m_target_sp;
};

} // namespace

TEST_F(TargetModuleUnloadTest, ModulesDidUnloadNotifiesPlatform) {
  ModuleSP module_a_sp = AddModule("TestModule.so");
  ModuleSP module_b_sp = AddModule("AndroidModule.so");

  ModuleList unloaded;
  unloaded.Append(module_a_sp);
  m_target_sp->GetImages().Remove(module_a_sp, /*notify=*/false);
  m_target_sp->ModulesDidUnload(unloaded, /*delete_locations=*/true);

  ASSERT_EQ(Notifications().size(), 1u);
  EXPECT_EQ(Notifications()[0].target, m_target_sp.get());
  EXPECT_THAT(Notifications()[0].modules, ElementsAre(module_a_sp));

  ModuleList empty;
  m_target_sp->ModulesDidUnload(empty, /*delete_locations=*/false);
  EXPECT_EQ(Notifications().size(), 1u);
}

TEST_F(TargetModuleUnloadTest, RemovingModuleNotifiesPlatform) {
  ModuleSP module_a_sp = AddModule("TestModule.so");
  ModuleSP module_b_sp = AddModule("AndroidModule.so");

  m_target_sp->GetImages().Remove(module_b_sp);

  ASSERT_EQ(Notifications().size(), 1u);
  EXPECT_EQ(Notifications()[0].target, m_target_sp.get());
  EXPECT_THAT(Notifications()[0].modules, ElementsAre(module_b_sp));
}

TEST_F(TargetModuleUnloadTest, ClearModulesNotifiesPlatform) {
  ModuleSP module_a_sp = AddModule("TestModule.so");
  ModuleSP module_b_sp = AddModule("AndroidModule.so");

  m_target_sp->ClearModules(/*delete_locations=*/true);

  ASSERT_EQ(Notifications().size(), 1u);
  EXPECT_EQ(Notifications()[0].target, m_target_sp.get());
  EXPECT_THAT(Notifications()[0].modules,
              ElementsAre(module_a_sp, module_b_sp));
}

TEST_F(TargetModuleUnloadTest, ReplacingModuleNotifiesPlatform) {
  ModuleSP old_module_sp = AddModule("TestModule.so");
  ModuleSP new_module_sp = MakeModule("AndroidModule.so");

  ASSERT_TRUE(
      m_target_sp->GetImages().ReplaceModule(old_module_sp, new_module_sp));

  ASSERT_EQ(Notifications().size(), 1u);
  EXPECT_EQ(Notifications()[0].target, m_target_sp.get());
  EXPECT_THAT(Notifications()[0].modules, ElementsAre(old_module_sp));
}

TEST_F(TargetModuleUnloadTest, DestroyNotifiesPlatform) {
  ModuleSP module_a_sp = AddModule("TestModule.so");
  ModuleSP module_b_sp = AddModule("AndroidModule.so");

  m_debugger_sp->GetTargetList().DeleteTarget(m_target_sp);
  m_target_sp->Destroy();

  ASSERT_EQ(Notifications().size(), 1u);
  EXPECT_EQ(Notifications()[0].target, m_target_sp.get());
  EXPECT_THAT(Notifications()[0].modules,
              ElementsAre(module_a_sp, module_b_sp));
}

TEST_F(TargetModuleUnloadTest, DestroyWithoutModulesDoesNotNotifyPlatform) {
  m_debugger_sp->GetTargetList().DeleteTarget(m_target_sp);
  m_target_sp->Destroy();

  EXPECT_THAT(Notifications(), IsEmpty());
}
