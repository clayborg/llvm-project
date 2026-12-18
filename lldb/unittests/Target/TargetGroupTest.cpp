//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/TargetGroup.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Interpreter/CommandInterpreter.h"
#include "lldb/Interpreter/CommandReturnObject.h"
#include "lldb/Target/ExecutionContext.h"
#include "lldb/Target/Platform.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/RegisterContext.h"
#include "lldb/Target/StopInfo.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/TargetGroupList.h"
#include "lldb/Target/TargetList.h"
#include "lldb/Target/Thread.h"
#include "lldb/Target/UnixSignals.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/Event.h"
#include "lldb/Utility/Listener.h"
#include "llvm/Support/Casting.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <chrono>
#include <future>
#include <thread>

using namespace lldb;
using namespace lldb_private;

namespace {
class TargetGroupTest : public ::testing::Test {
public:
  void SetUp() override {
    FileSystem::Initialize();
    HostInfo::Initialize();
    platform_linux::PlatformLinux::Initialize();
    ArchSpec arch("x86_64-pc-linux");
    PlatformSP platform_sp =
        platform_linux::PlatformLinux::CreateInstance(true, &arch);
    ASSERT_TRUE(platform_sp);
    Platform::SetHostPlatform(platform_sp);
  }

  void TearDown() override {
    platform_linux::PlatformLinux::Terminate();
    HostInfo::Terminate();
    FileSystem::Terminate();
  }

  static Status SetSyncMode(Target &target, llvm::StringRef mode) {
    ExecutionContext context(&target,
                             /*fill_current_process_thread_frame=*/false);
    return target.GetDebugger().SetPropertyValue(
        &context, eVarSetOperationAssign, "target-group.sync-enabled", mode);
  }

  static OptionValueSP GetSyncSetting(Target &target) {
    ExecutionContext context(&target,
                             /*fill_current_process_thread_frame=*/false);
    Status error;
    OptionValueSP setting_sp = target.GetDebugger().GetPropertyValue(
        &context, "target-group.sync-enabled", error);
    EXPECT_TRUE(error.Success());
    return setting_sp;
  }

  TargetSP CreateTarget(Debugger &debugger) {
    ArchSpec arch("x86_64-pc-linux");
    TargetSP target_sp;
    PlatformSP platform_sp;
    Status error = debugger.GetTargetList().CreateTarget(
        debugger, "", arch, eLoadDependentsNo, platform_sp, target_sp);
    EXPECT_TRUE(error.Success());
    return target_sp;
  }
};

/// Stop handling needs a frame, but these tests never read registers.
class NoRegisterContext : public RegisterContext {
public:
  using RegisterContext::RegisterContext;

  void InvalidateAllRegisters() override {}
  size_t GetRegisterCount() override { return 0; }
  const RegisterInfo *GetRegisterInfoAtIndex(size_t reg) override {
    return nullptr;
  }
  size_t GetRegisterSetCount() override { return 0; }
  const RegisterSet *GetRegisterSet(size_t reg_set) override { return nullptr; }
  bool ReadRegister(const RegisterInfo *reg_info,
                    RegisterValue &reg_value) override {
    return false;
  }
  bool WriteRegister(const RegisterInfo *reg_info,
                     const RegisterValue &reg_value) override {
    return false;
  }
};

/// Report a signal unless the test supplies a different stop reason.
class GroupMemberThread : public Thread {
public:
  using Thread::Thread;
  ~GroupMemberThread() override { DestroyThread(); }

  void Suspend() { SetTemporaryResumeState(eStateSuspended); }

  void PresetStopInfo(StopInfoSP stop_info_sp) { SetStopInfo(stop_info_sp); }

  void RefreshStateAfterStop() override {}
  RegisterContextSP GetRegisterContext() override {
    if (!m_reg_context_sp)
      m_reg_context_sp = std::make_shared<NoRegisterContext>(*this, 0);
    return m_reg_context_sp;
  }
  RegisterContextSP CreateRegisterContextForFrame(StackFrame *frame) override {
    return GetRegisterContext();
  }
  bool CalculateStopInfo() override {
    if (stop_info_gate.valid()) {
      computing_stop_info.set_value();
      stop_info_gate.get();
    }
    SetStopInfo(StopInfo::CreateStopReasonWithSignal(*this, stop_signal));
    return true;
  }

  int stop_signal = LLDB_INVALID_SIGNAL_NUMBER;
  std::promise<void> computing_stop_info;
  std::future<void> stop_info_gate;
};

/// The test drives public events without a private state thread. Interrupts
/// go to the test listener, which lets us choose when each peer responds.
class GroupMemberProcess : public Process {
public:
  GroupMemberProcess(TargetSP target_sp, ListenerSP listener_sp)
      : Process(target_sp, listener_sp) {
    m_private_state.SetValue(eStateStopped);
    SetPublicState(eStateStopped, /*restarted=*/false);
    m_user_stop_state = UserStopState::Stopped;
  }

  bool CanDebug(TargetSP target, bool plugin_specified_by_name) override {
    return true;
  }
  Status DoDestroy() override { return {}; }
  bool DestroyRequiresHalt() override { return false; }
  void RefreshStateAfterStop() override {}
  size_t DoReadMemory(const ProcessAddress &process_addr, void *buf,
                      size_t size, Status &error) override {
    return 0;
  }
  bool DoUpdateThreadList(ThreadList &old_thread_list,
                          ThreadList &new_thread_list) override {
    return false;
  }
  llvm::StringRef GetPluginName() override { return "GroupMember"; }

  Status DoResume(RunDirection direction) override {
    ++resume_count;
    if (fail_resume)
      return Status::FromErrorString("the process does not resume");
    if (resume_gate.valid()) {
      resuming.set_value();
      resume_gate.get();
    }
    SetPrivateState(eStateRunning);
    SetPublicState(eStateRunning, /*restarted=*/false);
    return {};
  }

  /// Queue a stop without consuming it. A restarted event represents a
  /// stop that LLDB continued, for example after a false condition.
  void DeliverStop(bool interrupted = false, bool restarted = false) {
    SetPrivateState(eStateStopped);
    EventSP event_sp = GetStopEventForStopID(GetLastNaturalStopID());
    ProcessEventData::SetUpdateStateOnRemoval(event_sp.get());
    ProcessEventData::SetInterruptedInEvent(event_sp.get(), interrupted);
    ProcessEventData::SetRestartedInEvent(event_sp.get(), restarted);
    BroadcastEvent(event_sp);
  }

  // GetState() returns the private state without a private state thread.
  StateType GetPublicState() { return m_public_state.GetValue(); }

  std::promise<void> resuming;
  std::future<void> resume_gate;
  int resume_count = 0;
  bool fail_resume = false;
};

/// A CPU process and an accelerator process in a group with run control.
class TargetGroupRunControlTest : public TargetGroupTest {
public:
  void SetUp() override {
    TargetGroupTest::SetUp();
    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);
    m_cpu_target_sp = CreateTarget(*m_debugger_sp);
    m_gpu_target_sp = CreateTarget(*m_debugger_sp);
    ASSERT_TRUE(m_cpu_target_sp);
    ASSERT_TRUE(m_gpu_target_sp);
    m_listener_sp = Listener::MakeListener("test-listener");
    m_cpu_sp =
        std::make_shared<GroupMemberProcess>(m_cpu_target_sp, m_listener_sp);
    m_gpu_sp =
        std::make_shared<GroupMemberProcess>(m_gpu_target_sp, m_listener_sp);
    m_cpu_target_sp->SetProcessSP(m_cpu_sp);
    m_gpu_target_sp->SetProcessSP(m_gpu_sp);

    m_group_sp =
        m_debugger_sp->GetTargetGroupList()
            .CreateTargetGroup<TargetGroupCPUAndAccelerators>("run control");
    ASSERT_TRUE(m_group_sp);
    ASSERT_THAT_ERROR(
        m_group_sp->AddTarget(m_cpu_target_sp, TargetGroup::Role::CPU),
        llvm::Succeeded());
    ASSERT_THAT_ERROR(
        m_group_sp->AddTarget(m_gpu_target_sp, TargetGroup::Role::Accelerator),
        llvm::Succeeded());

    EXPECT_FALSE(m_group_sp->IsRunControlEnabled());
    ASSERT_TRUE(SetSyncMode(*m_cpu_target_sp, "enabled").Success());
  }

  void TearDown() override {
    m_cpu_sp.reset();
    m_gpu_sp.reset();
    Debugger::Destroy(m_debugger_sp);
    TargetGroupTest::TearDown();
  }

  /// Consume exactly one state event without touching queued interrupts.
  void PullStop(GroupMemberProcess &process) {
    EventSP event_sp;
    ASSERT_TRUE(m_listener_sp->GetEventForBroadcasterWithType(
        &process, Process::eBroadcastBitStateChanged, event_sp,
        std::chrono::seconds(0)));
  }

  void StopAndPull(GroupMemberProcess &process, bool interrupted = false) {
    process.DeliverStop(interrupted);
    PullStop(process);
  }

  static void ExpectResumeRefused(const Status &error) {
    EXPECT_STREQ("cannot resume until all target group members have stopped",
                 error.AsCString());
  }

  static void SetInterruptTimeout(Process &process, const char *seconds) {
    ASSERT_TRUE(process
                    .SetPropertyValue(nullptr, eVarSetOperationAssign,
                                      "interrupt-timeout", seconds)
                    .Success());
  }

  /// Interrupts are queued synchronously. Checking consumes one request.
  bool WasInterrupted(Process &process) {
    EventSP event_sp;
    return m_listener_sp->GetEventForBroadcasterWithType(
        &process, Process::eBroadcastBitInterrupt, event_sp,
        std::chrono::seconds(0));
  }

  /// Add another accelerator, which is stopped, to the group.
  std::shared_ptr<GroupMemberProcess> AddAccelerator() {
    TargetSP target_sp = CreateTarget(*m_debugger_sp);
    auto process_sp =
        std::make_shared<GroupMemberProcess>(target_sp, m_listener_sp);
    target_sp->SetProcessSP(process_sp);
    EXPECT_THAT_ERROR(
        m_group_sp->AddTarget(target_sp, TargetGroup::Role::Accelerator),
        llvm::Succeeded());
    return process_sp;
  }

  /// Add a thread to \p process that stops for \p signal.
  static std::shared_ptr<GroupMemberThread>
  AddThread(GroupMemberProcess &process, const char *signal) {
    auto thread_sp = std::make_shared<GroupMemberThread>(
        process, process.GetThreadList().GetSize(false) + 1);
    thread_sp->stop_signal =
        process.GetUnixSignals()->GetSignalNumberFromName(signal);
    EXPECT_NE(LLDB_INVALID_SIGNAL_NUMBER, thread_sp->stop_signal);
    process.GetThreadList().AddThread(thread_sp);
    return thread_sp;
  }

  static ThreadPlanSP QueueStep(Thread &thread) {
    Status error;
    return thread.QueueThreadPlanForStepSingleInstruction(
        /*step_over=*/false, /*abort_other_plans=*/false,
        /*stop_other_threads=*/true, error);
  }

  DebuggerSP m_debugger_sp;
  std::shared_ptr<TargetGroupCPUAndAccelerators> m_group_sp;
  TargetSP m_cpu_target_sp;
  TargetSP m_gpu_target_sp;
  ListenerSP m_listener_sp;
  std::shared_ptr<GroupMemberProcess> m_cpu_sp;
  std::shared_ptr<GroupMemberProcess> m_gpu_sp;
};

} // namespace

TEST_F(TargetGroupTest, StoresTargetRoles) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP cpu_target_sp = CreateTarget(*debugger_sp);
  TargetSP accelerator_target_sp = CreateTarget(*debugger_sp);
  ASSERT_TRUE(cpu_target_sp);
  ASSERT_TRUE(accelerator_target_sp);

  TargetGroupList &groups = debugger_sp->GetTargetGroupList();
  TargetGroupSP group_sp =
      groups.CreateTargetGroup("CPU and accelerator targets");
  ASSERT_TRUE(group_sp);
  EXPECT_EQ("CPU and accelerator targets", group_sp->GetDescription());

  EXPECT_THAT_ERROR(group_sp->AddTarget(cpu_target_sp, TargetGroup::Role::CPU),
                    llvm::Succeeded());
  EXPECT_THAT_ERROR(group_sp->AddTarget(accelerator_target_sp,
                                        TargetGroup::Role::Accelerator),
                    llvm::Succeeded());

  EXPECT_EQ(std::optional(TargetGroup::Role::CPU),
            group_sp->GetRole(cpu_target_sp));
  EXPECT_EQ(std::optional(TargetGroup::Role::Accelerator),
            group_sp->GetRole(accelerator_target_sp));
  EXPECT_EQ(std::vector<TargetSP>{cpu_target_sp},
            group_sp->GetTargets(TargetGroup::Role::CPU));
  EXPECT_EQ(std::vector<TargetSP>{accelerator_target_sp},
            group_sp->GetTargets(TargetGroup::Role::Accelerator));
  EXPECT_EQ(2U, group_sp->GetTargets().size());

  EXPECT_THAT_ERROR(group_sp->AddTarget(cpu_target_sp, TargetGroup::Role::CPU),
                    llvm::Succeeded());
  EXPECT_THAT_ERROR(
      group_sp->AddTarget(cpu_target_sp, TargetGroup::Role::Accelerator),
      llvm::FailedWithMessage(
          "target is already in the group with a different role"));
  EXPECT_EQ(std::optional(TargetGroup::Role::CPU),
            group_sp->GetRole(cpu_target_sp));
  EXPECT_EQ(1U, group_sp->GetTargets(TargetGroup::Role::CPU).size());
  EXPECT_EQ(1U, group_sp->GetTargets(TargetGroup::Role::Accelerator).size());

  ASSERT_EQ(1U, cpu_target_sp->GetTargetGroups().size());
  EXPECT_EQ(group_sp, cpu_target_sp->GetTargetGroups().front());
  EXPECT_EQ(std::vector<TargetGroupSP>{group_sp}, groups.GetGroups());
}

TEST_F(TargetGroupTest, CPUAndAcceleratorsValidatesTargetMembership) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP cpu_target_sp = CreateTarget(*debugger_sp);
  TargetSP second_cpu_target_sp = CreateTarget(*debugger_sp);
  TargetSP first_accelerator_target_sp = CreateTarget(*debugger_sp);
  TargetSP second_accelerator_target_sp = CreateTarget(*debugger_sp);
  ASSERT_TRUE(cpu_target_sp);
  ASSERT_TRUE(second_cpu_target_sp);
  ASSERT_TRUE(first_accelerator_target_sp);
  ASSERT_TRUE(second_accelerator_target_sp);

  TargetGroupList &groups = debugger_sp->GetTargetGroupList();
  TargetGroupSP unrelated_group_sp =
      groups.CreateTargetGroup("unrelated CPU group");
  ASSERT_TRUE(unrelated_group_sp);
  EXPECT_FALSE(
      llvm::isa<TargetGroupCPUAndAccelerators>(unrelated_group_sp.get()));
  EXPECT_THAT_ERROR(
      unrelated_group_sp->AddTarget(cpu_target_sp, TargetGroup::Role::CPU),
      llvm::Succeeded());
  EXPECT_THAT_ERROR(unrelated_group_sp->AddTarget(second_cpu_target_sp,
                                                  TargetGroup::Role::CPU),
                    llvm::Succeeded());

  EXPECT_FALSE(
      cpu_target_sp
          ->GetFirstTargetGroupOfType<TargetGroupCPUAndAccelerators>());

  auto group_sp = groups.CreateTargetGroup<TargetGroupCPUAndAccelerators>(
      "CPU and accelerator targets");
  ASSERT_TRUE(group_sp);
  EXPECT_TRUE(llvm::isa<TargetGroupCPUAndAccelerators>(group_sp.get()));
  EXPECT_FALSE(group_sp->GetCPUTarget());

  EXPECT_THAT_ERROR(
      group_sp->AddTarget(first_accelerator_target_sp,
                          TargetGroup::Role::Accelerator),
      llvm::FailedWithMessage(
          "the group must contain one CPU target before adding accelerators"));
  EXPECT_TRUE(group_sp->GetTargets().empty());
  EXPECT_TRUE(first_accelerator_target_sp->GetTargetGroups().empty());

  EXPECT_THAT_ERROR(group_sp->AddTarget(cpu_target_sp, TargetGroup::Role::CPU),
                    llvm::Succeeded());
  EXPECT_EQ(cpu_target_sp, group_sp->GetCPUTarget());
  std::shared_ptr<TargetGroupCPUAndAccelerators> other =
      groups.CreateTargetGroup<TargetGroupCPUAndAccelerators>("other");
  EXPECT_THAT_ERROR(
      other->AddTarget(cpu_target_sp, TargetGroup::Role::CPU),
      llvm::FailedWithMessage("target already belongs to a run control group"));
  EXPECT_EQ(group_sp,
            cpu_target_sp
                ->GetFirstTargetGroupOfType<TargetGroupCPUAndAccelerators>());
  EXPECT_EQ((std::vector<TargetGroupSP>{unrelated_group_sp, group_sp}),
            cpu_target_sp->GetTargetGroups());
  EXPECT_THAT_ERROR(
      group_sp->AddTarget(second_cpu_target_sp, TargetGroup::Role::CPU),
      llvm::FailedWithMessage(
          "the CPU target must be the first target in the group"));
  EXPECT_EQ(std::vector<TargetGroupSP>{unrelated_group_sp},
            second_cpu_target_sp->GetTargetGroups());

  EXPECT_THAT_ERROR(group_sp->AddTarget(first_accelerator_target_sp,
                                        TargetGroup::Role::Accelerator),
                    llvm::Succeeded());
  EXPECT_THAT_ERROR(group_sp->AddTarget(second_accelerator_target_sp,
                                        TargetGroup::Role::Accelerator),
                    llvm::Succeeded());
  EXPECT_THAT_ERROR(group_sp->AddTarget(cpu_target_sp, TargetGroup::Role::CPU),
                    llvm::Succeeded());

  EXPECT_EQ(std::vector<TargetSP>{cpu_target_sp},
            group_sp->GetTargets(TargetGroup::Role::CPU));
  EXPECT_EQ((std::vector<TargetSP>{first_accelerator_target_sp,
                                   second_accelerator_target_sp}),
            group_sp->GetTargets(TargetGroup::Role::Accelerator));
}

TEST_F(TargetGroupTest, DeleteGroupReleasesDebuggerOwnership) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP target_sp = CreateTarget(*debugger_sp);
  ASSERT_TRUE(target_sp);
  TargetGroupList &groups = debugger_sp->GetTargetGroupList();
  TargetGroupSP group_sp = groups.CreateTargetGroup("related targets");
  EXPECT_THAT_ERROR(group_sp->AddTarget(target_sp, TargetGroup::Role::CPU),
                    llvm::Succeeded());

  EXPECT_TRUE(groups.DeleteTargetGroup(group_sp));
  EXPECT_TRUE(groups.GetGroups().empty());
  ASSERT_EQ(1U, target_sp->GetTargetGroups().size());
  EXPECT_EQ(group_sp, target_sp->GetTargetGroups().front());

  TargetGroupWP group_wp = group_sp;
  group_sp.reset();
  EXPECT_FALSE(group_wp.expired());
  ASSERT_EQ(1U, target_sp->GetTargetGroups().size());
  group_sp = target_sp->GetTargetGroups().front();
  EXPECT_TRUE(group_sp->RemoveTarget(target_sp));
  group_sp.reset();
  EXPECT_TRUE(group_wp.expired());
  EXPECT_TRUE(target_sp->GetTargetGroups().empty());
}

TEST_F(TargetGroupTest, TargetDestructionRemovesEveryMembership) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP target_sp = CreateTarget(*debugger_sp);
  TargetSP survivor_sp = CreateTarget(*debugger_sp);
  ASSERT_TRUE(target_sp);
  ASSERT_TRUE(survivor_sp);
  TargetGroupList &groups = debugger_sp->GetTargetGroupList();
  TargetGroupSP first_group_sp = groups.CreateTargetGroup("first group");
  TargetGroupSP second_group_sp = groups.CreateTargetGroup("second group");
  EXPECT_THAT_ERROR(
      first_group_sp->AddTarget(target_sp, TargetGroup::Role::CPU),
      llvm::Succeeded());
  EXPECT_THAT_ERROR(
      second_group_sp->AddTarget(target_sp, TargetGroup::Role::Accelerator),
      llvm::Succeeded());
  EXPECT_THAT_ERROR(
      second_group_sp->AddTarget(survivor_sp, TargetGroup::Role::CPU),
      llvm::Succeeded());

  target_sp->Destroy();

  EXPECT_TRUE(target_sp->GetTargetGroups().empty());
  EXPECT_EQ(std::vector<TargetGroupSP>{second_group_sp}, groups.GetGroups());
  EXPECT_EQ(std::nullopt, first_group_sp->GetRole(target_sp));
  EXPECT_EQ(std::nullopt, second_group_sp->GetRole(target_sp));
  EXPECT_EQ(std::optional(TargetGroup::Role::CPU),
            second_group_sp->GetRole(survivor_sp));

  survivor_sp->Destroy();
  EXPECT_TRUE(groups.GetGroups().empty());
}

TEST_F(TargetGroupTest, RejectsTargetFromAnotherDebugger) {
  DebuggerSP group_debugger_sp = Debugger::CreateInstance();
  DebuggerSP target_debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(group_debugger_sp);
  ASSERT_TRUE(target_debugger_sp);

  TargetSP target_sp = CreateTarget(*target_debugger_sp);
  ASSERT_TRUE(target_sp);
  TargetGroupSP group_sp =
      group_debugger_sp->GetTargetGroupList().CreateTargetGroup(
          "related targets");
  ASSERT_TRUE(group_sp);

  EXPECT_THAT_ERROR(
      group_sp->AddTarget(target_sp, TargetGroup::Role::CPU),
      llvm::FailedWithMessage("target belongs to a different debugger"));
  EXPECT_TRUE(group_sp->GetTargets().empty());
  EXPECT_TRUE(target_sp->GetTargetGroups().empty());
}

TEST_F(TargetGroupTest, RejectsInvalidTarget) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP target_sp = CreateTarget(*debugger_sp);
  ASSERT_TRUE(target_sp);
  TargetGroupSP group_sp =
      debugger_sp->GetTargetGroupList().CreateTargetGroup("related targets");
  ASSERT_TRUE(group_sp);

  target_sp->Destroy();
  EXPECT_THAT_ERROR(group_sp->AddTarget(target_sp, TargetGroup::Role::CPU),
                    llvm::FailedWithMessage(
                        "cannot add an invalid target to a target group"));
  EXPECT_TRUE(group_sp->GetTargets().empty());
  EXPECT_TRUE(target_sp->GetTargetGroups().empty());
}

TEST_F(TargetGroupTest, ListsNoTargetGroups) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  CommandReturnObject result(/*colors=*/false);
  EXPECT_TRUE(debugger_sp->GetCommandInterpreter().HandleCommand(
      "target groups list", eLazyBoolNo, result));
  EXPECT_TRUE(result.Succeeded());
  EXPECT_TRUE(result.GetErrorString().empty());
  EXPECT_EQ("No target groups.\n", result.GetOutputString());
}

TEST_F(TargetGroupTest, ListsTargetGroupsAndMembers) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP cpu_target_sp = CreateTarget(*debugger_sp);
  TargetSP accelerator_target_sp = CreateTarget(*debugger_sp);
  ASSERT_TRUE(cpu_target_sp);
  ASSERT_TRUE(accelerator_target_sp);

  TargetGroupSP group_sp = debugger_sp->GetTargetGroupList().CreateTargetGroup(
      "CPU and accelerator targets");
  ASSERT_TRUE(group_sp);
  EXPECT_THAT_ERROR(group_sp->AddTarget(cpu_target_sp, TargetGroup::Role::CPU),
                    llvm::Succeeded());
  EXPECT_THAT_ERROR(group_sp->AddTarget(accelerator_target_sp,
                                        TargetGroup::Role::Accelerator),
                    llvm::Succeeded());

  CommandReturnObject result(/*colors=*/false);
  EXPECT_TRUE(debugger_sp->GetCommandInterpreter().HandleCommand(
      "target groups list", eLazyBoolNo, result));
  EXPECT_TRUE(result.Succeeded());
  EXPECT_TRUE(result.GetErrorString().empty());
  EXPECT_EQ("group #0: CPU and accelerator targets\n"
            "  target #0: CPU\n"
            "  target #1: accelerator\n",
            result.GetOutputString());
}

TEST_F(TargetGroupTest, FiltersTargetGroups) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP first_target_sp = CreateTarget(*debugger_sp);
  TargetSP second_target_sp = CreateTarget(*debugger_sp);
  ASSERT_TRUE(first_target_sp);
  ASSERT_TRUE(second_target_sp);

  TargetGroupList &groups = debugger_sp->GetTargetGroupList();
  TargetGroupSP first_group_sp = groups.CreateTargetGroup("first group");
  TargetGroupSP second_group_sp = groups.CreateTargetGroup("second group");
  ASSERT_TRUE(first_group_sp);
  ASSERT_TRUE(second_group_sp);
  EXPECT_THAT_ERROR(
      first_group_sp->AddTarget(first_target_sp, TargetGroup::Role::CPU),
      llvm::Succeeded());
  EXPECT_THAT_ERROR(second_group_sp->AddTarget(second_target_sp,
                                               TargetGroup::Role::Accelerator),
                    llvm::Succeeded());

  {
    CommandReturnObject result(/*colors=*/false);
    EXPECT_TRUE(debugger_sp->GetCommandInterpreter().HandleCommand(
        "target groups list 1", eLazyBoolNo, result));
    EXPECT_TRUE(result.Succeeded());
    EXPECT_TRUE(result.GetErrorString().empty());
    EXPECT_EQ("group #1: second group\n"
              "  target #1: accelerator\n",
              result.GetOutputString());
  }

  {
    CommandReturnObject result(/*colors=*/false);
    EXPECT_TRUE(debugger_sp->GetCommandInterpreter().HandleCommand(
        "target groups list --target 0", eLazyBoolNo, result));
    EXPECT_TRUE(result.Succeeded());
    EXPECT_TRUE(result.GetErrorString().empty());
    EXPECT_EQ("group #0: first group\n"
              "  target #0: CPU\n",
              result.GetOutputString());
  }

  {
    CommandReturnObject result(/*colors=*/false);
    EXPECT_TRUE(debugger_sp->GetCommandInterpreter().HandleCommand(
        "target groups list 1 --target 0", eLazyBoolNo, result));
    EXPECT_TRUE(result.Succeeded());
    EXPECT_TRUE(result.GetErrorString().empty());
    EXPECT_EQ("No matching target groups.\n", result.GetOutputString());
  }
}

TEST_F(TargetGroupRunControlTest,
       StopInterruptsPeersAndRefusesResumeUntilTheyStop) {
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  std::shared_ptr<GroupMemberThread> thread = AddThread(*m_gpu_sp, "SIGSTOP");
  m_debugger_sp->GetTargetList().SetSelectedTarget(m_gpu_target_sp);

  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));

  // Neither Continue nor another interrupt duplicates the request.
  ExpectResumeRefused(m_cpu_sp->Resume());
  m_cpu_sp->SendAsyncInterrupt();
  EXPECT_FALSE(WasInterrupted(*m_gpu_sp));
  EXPECT_FALSE(WasInterrupted(*m_cpu_sp));

  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  EXPECT_EQ(eStopReasonTargetSync, thread->GetStopReason());
  EXPECT_FALSE(WasInterrupted(*m_cpu_sp));
  EXPECT_EQ(m_cpu_target_sp,
            m_debugger_sp->GetTargetList().GetSelectedTarget());

  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, SuspendedThreadsKeepTheirEarlierStops) {
  // Suspended threads can still show an earlier breakpoint or SIGSTOP.
  // Only the thread that ran can report the group interrupt.
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  std::shared_ptr<GroupMemberThread> breakpoint_sp =
      AddThread(*m_gpu_sp, "SIGSTOP");
  breakpoint_sp->Suspend();
  breakpoint_sp->PresetStopInfo(
      StopInfo::CreateStopReasonWithBreakpointSiteID(*breakpoint_sp, 1));
  std::shared_ptr<GroupMemberThread> signal_sp =
      AddThread(*m_gpu_sp, "SIGSTOP");
  signal_sp->Suspend();
  signal_sp->PresetStopInfo(
      StopInfo::CreateStopReasonWithSignal(*signal_sp, signal_sp->stop_signal));
  std::shared_ptr<GroupMemberThread> interrupted_sp =
      AddThread(*m_gpu_sp, "SIGSTOP");
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);

  EXPECT_EQ(eStopReasonBreakpoint, breakpoint_sp->GetStopReason());
  EXPECT_EQ(eStopReasonSignal, signal_sp->GetStopReason());
  EXPECT_EQ(eStopReasonTargetSync, interrupted_sp->GetStopReason());
}

TEST_F(TargetGroupRunControlTest, FaultWinsOverGroupInterrupt) {
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  std::shared_ptr<GroupMemberThread> interrupted_sp =
      AddThread(*m_gpu_sp, "SIGSTOP");
  std::shared_ptr<GroupMemberThread> faulting_sp =
      AddThread(*m_gpu_sp, "SIGSEGV");
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));

  // Even with the interrupt flag set, a fault on another thread means the
  // process has its own reason to stop. Leave both threads' reasons intact.
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  EXPECT_EQ(eStopReasonSignal, interrupted_sp->GetStopReason());
  EXPECT_EQ(eStopReasonSignal, faulting_sp->GetStopReason());
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, ResumeIsRefusedWhileAPeerPublishesItsStop) {
  // Pause while LLDB determines the GPU's stop reason. Continue must
  // still wait for that work even after the interrupt timeout expires.
  SetInterruptTimeout(*m_gpu_sp, "0");
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  std::shared_ptr<GroupMemberThread> thread_sp =
      AddThread(*m_gpu_sp, "SIGSTOP");
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));

  std::promise<void> gate;
  std::future<void> computing = thread_sp->computing_stop_info.get_future();
  thread_sp->stop_info_gate = gate.get_future();
  m_gpu_sp->DeliverStop(/*interrupted=*/true);
  std::thread gpu_thread([this] { PullStop(*m_gpu_sp); });
  const std::future_status labeling =
      computing.wait_for(std::chrono::seconds(10));
  Status refused = m_cpu_sp->Resume();
  gate.set_value();
  gpu_thread.join();

  ASSERT_EQ(std::future_status::ready, labeling);
  ExpectResumeRefused(refused);
  EXPECT_EQ(eStopReasonTargetSync, thread_sp->GetStopReason());
  const int gpu_resumes = m_gpu_sp->resume_count;
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
  EXPECT_EQ(gpu_resumes + 1, m_gpu_sp->resume_count);
}

TEST_F(TargetGroupRunControlTest, PeerEvaluatingAnExpressionIsNotInterrupted) {
  // Interrupting a breakpoint condition could change its result.
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  m_gpu_sp->SetRunningUserExpression(true);
  StopAndPull(*m_cpu_sp);
  ExpectResumeRefused(m_cpu_sp->Resume());
  EXPECT_FALSE(WasInterrupted(*m_gpu_sp));

  m_gpu_sp->SetRunningUserExpression(false);
  ExpectResumeRefused(m_cpu_sp->Resume());
  EXPECT_FALSE(WasInterrupted(*m_gpu_sp));
  m_gpu_sp->DeliverStop(/*interrupted=*/false, /*restarted=*/true);
  PullStop(*m_gpu_sp);
  EXPECT_TRUE(WasInterrupted(*m_gpu_sp));
}

TEST_F(TargetGroupRunControlTest,
       PeerRestartedByAFalseConditionIsInterruptedAgain) {
  // The first interrupt arrived while the GPU was already stopped.
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));

  m_gpu_sp->DeliverStop(/*interrupted=*/false, /*restarted=*/true);
  PullStop(*m_gpu_sp);
  EXPECT_TRUE(WasInterrupted(*m_gpu_sp));
  EXPECT_FALSE(m_gpu_sp->IsStoppedForUser());
}

TEST_F(TargetGroupTest, NewGroupsInheritDebuggerDefault) {
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  TargetSP cpu_sp = CreateTarget(*debugger_sp);
  TargetSP unrelated_sp = CreateTarget(*debugger_sp);
  ASSERT_TRUE(SetSyncMode(*cpu_sp, "enabled").Success());

  TargetGroupList &groups = debugger_sp->GetTargetGroupList();
  std::shared_ptr<TargetGroupCPUAndAccelerators> first =
      groups.CreateTargetGroup<TargetGroupCPUAndAccelerators>("first");
  ASSERT_THAT_ERROR(first->AddTarget(cpu_sp, TargetGroup::Role::CPU),
                    llvm::Succeeded());
  EXPECT_TRUE(first->IsRunControlEnabled());

  // An ungrouped target changes the default only for future groups.
  ASSERT_TRUE(SetSyncMode(*unrelated_sp, "disabled").Success());
  std::shared_ptr<TargetGroupCPUAndAccelerators> second =
      groups.CreateTargetGroup<TargetGroupCPUAndAccelerators>("second");
  ASSERT_THAT_ERROR(second->AddTarget(unrelated_sp, TargetGroup::Role::CPU),
                    llvm::Succeeded());
  EXPECT_TRUE(first->IsRunControlEnabled());
  EXPECT_FALSE(second->IsRunControlEnabled());
  EXPECT_NE(GetSyncSetting(*cpu_sp), GetSyncSetting(*unrelated_sp));
}

TEST_F(TargetGroupRunControlTest, MembersShareOneSetting) {
  OptionValueSP setting_sp = GetSyncSetting(*m_cpu_target_sp);
  ASSERT_TRUE(setting_sp);
  EXPECT_EQ(setting_sp, GetSyncSetting(*m_gpu_target_sp));
  std::shared_ptr<GroupMemberProcess> second_gpu = AddAccelerator();
  EXPECT_EQ(setting_sp, GetSyncSetting(second_gpu->GetTarget()));
  ASSERT_TRUE(SetSyncMode(*m_gpu_target_sp, "disabled").Success());
  EXPECT_FALSE(m_group_sp->IsRunControlEnabled());

  EXPECT_TRUE(m_group_sp->RemoveTarget(m_gpu_target_sp));
  EXPECT_NE(setting_sp, GetSyncSetting(*m_gpu_target_sp));
}

TEST_F(TargetGroupRunControlTest, PolicyChangesApplyToTheNextResume) {
  // Enabling synchronization doesn't take over an independent run.
  ASSERT_TRUE(SetSyncMode(*m_gpu_target_sp, "disabled").Success());
  ASSERT_TRUE(m_gpu_sp->Resume().Success());
  ASSERT_TRUE(SetSyncMode(*m_cpu_target_sp, "enabled").Success());
  ExpectResumeRefused(m_cpu_sp->Resume());
  StopAndPull(*m_gpu_sp);
  EXPECT_FALSE(WasInterrupted(*m_cpu_sp));

  // Disabling it doesn't abandon the running CPU when the GPU stops.
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  ASSERT_TRUE(SetSyncMode(*m_gpu_target_sp, "disabled").Success());
  StopAndPull(*m_gpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_cpu_sp));
  ExpectResumeRefused(m_gpu_sp->Resume());
  StopAndPull(*m_cpu_sp, /*interrupted=*/true);

  ASSERT_TRUE(m_gpu_sp->Resume().Success());
  EXPECT_EQ(1, m_cpu_sp->resume_count);
}

TEST_F(TargetGroupRunControlTest, GroupInterruptSentOnceToEveryRunningMember) {
  ASSERT_TRUE(m_gpu_sp->Resume().Success());
  m_gpu_sp->SendAsyncInterrupt();
  m_cpu_sp->SendAsyncInterrupt();
  EXPECT_TRUE(WasInterrupted(*m_gpu_sp));
  EXPECT_TRUE(WasInterrupted(*m_cpu_sp));
  EXPECT_FALSE(WasInterrupted(*m_gpu_sp));
  EXPECT_FALSE(WasInterrupted(*m_cpu_sp));

  std::shared_ptr<GroupMemberThread> cpu_thread =
      AddThread(*m_cpu_sp, "SIGSTOP");
  std::shared_ptr<GroupMemberThread> gpu_thread =
      AddThread(*m_gpu_sp, "SIGSTOP");
  StopAndPull(*m_cpu_sp, /*interrupted=*/true);
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  EXPECT_EQ(eStopReasonTargetSync, cpu_thread->GetStopReason());
  EXPECT_EQ(eStopReasonSignal, gpu_thread->GetStopReason());
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, BreakpointWinsAfterGroupInterruptRequest) {
  ASSERT_TRUE(m_gpu_sp->Resume().Success());
  std::shared_ptr<GroupMemberThread> cpu_thread =
      AddThread(*m_cpu_sp, "SIGSTOP");
  StopAndPull(*m_gpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_cpu_sp));

  // The CPU hit a breakpoint before the interrupt took effect. The event
  // records the request, while StopInfo records the actual breakpoint.
  m_cpu_sp->DeliverStop(/*interrupted=*/true);
  StopInfoSP breakpoint =
      StopInfo::CreateStopReasonWithBreakpointSiteID(*cpu_thread, 42);
  cpu_thread->PresetStopInfo(breakpoint);
  PullStop(*m_cpu_sp);
  EXPECT_EQ(breakpoint, cpu_thread->GetStopInfo());
  EXPECT_EQ(eStopReasonBreakpoint, cpu_thread->GetStopReason());
  EXPECT_FALSE(WasInterrupted(*m_gpu_sp));
  EXPECT_TRUE(m_gpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, PeerThatLeavesTheGroupNoLongerBlocksResume) {
  // The group can resume once the only GPU still running leaves it.
  std::shared_ptr<GroupMemberProcess> second_gpu_sp = AddAccelerator();
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*second_gpu_sp));
  StopAndPull(*second_gpu_sp, /*interrupted=*/true);

  ASSERT_TRUE(m_group_sp->RemoveTarget(m_gpu_target_sp));
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, PeerThatStopsOnItsOwnKeepsItsStopReason) {
  // An independent SIGSTOP looks like an interrupt. Its event was already
  // queued when the group asked the second GPU to stop.
  std::shared_ptr<GroupMemberProcess> second_gpu_sp = AddAccelerator();
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  std::shared_ptr<GroupMemberThread> thread_sp =
      AddThread(*second_gpu_sp, "SIGSTOP");

  m_gpu_sp->DeliverStop();
  second_gpu_sp->DeliverStop();
  PullStop(*m_gpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_cpu_sp));
  ASSERT_TRUE(WasInterrupted(*second_gpu_sp));
  PullStop(*second_gpu_sp);
  StopAndPull(*m_cpu_sp, /*interrupted=*/true);

  EXPECT_EQ(eStopReasonSignal, thread_sp->GetStopReason());
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, StopTimeoutIsFixedWhenTheGroupStops) {
  // The GPU's interrupt timeout expires immediately. Give the group longer
  // to receive its public stop, then clear the override during that wait.
  SetInterruptTimeout(*m_gpu_sp, "0");
  ExecutionContext context(m_gpu_target_sp, /*get_process=*/false);
  ASSERT_TRUE(m_debugger_sp
                  ->SetPropertyValue(&context, eVarSetOperationAssign,
                                     "target-group.stop-timeout", "60")
                  .Success());
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));
  ASSERT_TRUE(m_debugger_sp
                  ->SetPropertyValue(&context, eVarSetOperationClear,
                                     "target-group.stop-timeout", "")
                  .Success());
  ExpectResumeRefused(m_cpu_sp->Resume());
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);

  // The next group stop uses the GPU's interrupt timeout again.
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));
  Status error = m_cpu_sp->Resume();
  ASSERT_TRUE(error.Fail());
  EXPECT_TRUE(llvm::StringRef(error.AsCString()).contains("timed out"));
}

TEST_F(TargetGroupRunControlTest, TimeoutStillAcceptsLateStop) {
  SetInterruptTimeout(*m_gpu_sp, "0");
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));

  // An expired deadline changes the error, never the process states.
  for (int i = 0; i < 2; ++i) {
    Status error = m_cpu_sp->Resume();
    ASSERT_TRUE(error.Fail());
    EXPECT_TRUE(llvm::StringRef(error.AsCString()).contains("target #1"));
    EXPECT_TRUE(
        llvm::StringRef(error.AsCString())
            .contains("settings set target-group.sync-enabled disabled"));
    EXPECT_EQ(1, m_cpu_sp->resume_count);
    EXPECT_FALSE(WasInterrupted(*m_gpu_sp));
  }

  std::shared_ptr<GroupMemberThread> thread = AddThread(*m_gpu_sp, "SIGSTOP");
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  EXPECT_EQ(eStopReasonTargetSync, thread->GetStopReason());
  EXPECT_FALSE(WasInterrupted(*m_cpu_sp));
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  EXPECT_EQ(2, m_gpu_sp->resume_count);
}

TEST_F(TargetGroupRunControlTest, DisableAfterTimeoutLeavesPeersAlone) {
  SetInterruptTimeout(*m_gpu_sp, "0");
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));
  ASSERT_TRUE(m_cpu_sp->Resume().Fail());

  ASSERT_TRUE(SetSyncMode(*m_gpu_target_sp, "disabled").Success());
  EXPECT_EQ(1, m_cpu_sp->resume_count);
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  EXPECT_FALSE(WasInterrupted(*m_cpu_sp));
}

TEST_F(TargetGroupRunControlTest, FailedPeerStopsEarlierStartsAndSkipsCPU) {
  std::shared_ptr<GroupMemberProcess> second_gpu = AddAccelerator();
  second_gpu->fail_resume = true;
  Status error = m_cpu_sp->Resume();
  ASSERT_TRUE(error.Fail());
  EXPECT_STREQ("failed to resume target #2: the process does not resume",
               error.AsCString());
  EXPECT_EQ(0, m_cpu_sp->resume_count);
  EXPECT_EQ(1, m_gpu_sp->resume_count);
  EXPECT_TRUE(WasInterrupted(*m_gpu_sp));
  EXPECT_FALSE(WasInterrupted(*second_gpu));
  ExpectResumeRefused(m_cpu_sp->Resume());

  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  second_gpu->fail_resume = false;
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  EXPECT_EQ(1, m_cpu_sp->resume_count);
}

TEST_F(TargetGroupRunControlTest, FailedPeerPreservesStepThatAlreadyStarted) {
  std::shared_ptr<GroupMemberThread> thread = AddThread(*m_gpu_sp, "SIGSTOP");
  ThreadPlanSP plan = QueueStep(*thread);
  ASSERT_TRUE(plan);
  m_cpu_sp->fail_resume = true;
  ASSERT_TRUE(m_gpu_sp->Resume().Fail());
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));
  EXPECT_FALSE(WasInterrupted(*m_cpu_sp));
  EXPECT_EQ(plan.get(), thread->GetCurrentPlan());
}

TEST_F(TargetGroupRunControlTest, FailedPeerPreservesStepAtANewStop) {
  std::shared_ptr<GroupMemberThread> thread = AddThread(*m_gpu_sp, "SIGSTOP");
  ThreadPlanSP plan = QueueStep(*thread);
  ASSERT_TRUE(plan);
  // By the time the CPU fails, the GPU has already released its run lock.
  m_cpu_sp->AddPreResumeAction(
      [](void *baton) {
        auto &test = *static_cast<TargetGroupRunControlTest *>(baton);
        test.StopAndPull(*test.m_gpu_sp, /*interrupted=*/true);
        return true;
      },
      static_cast<TargetGroupRunControlTest *>(this));
  m_cpu_sp->fail_resume = true;
  ASSERT_TRUE(m_gpu_sp->Resume().Fail());
  ASSERT_TRUE(m_gpu_sp->IsStoppedForUser());
  EXPECT_EQ(plan.get(), thread->GetCurrentPlan());
}

TEST_F(TargetGroupRunControlTest, EarlyGPUStopInterruptsCPUAfterItStarts) {
  // The first GPU stops before the CPU starts. An interrupt sent to
  // the CPU at that point would be lost.
  std::shared_ptr<GroupMemberProcess> second_gpu = AddAccelerator();
  std::promise<void> gate;
  std::future<void> resuming = second_gpu->resuming.get_future();
  second_gpu->resume_gate = gate.get_future();
  Status error;
  std::thread resume_thread([&] { error = m_cpu_sp->Resume(); });
  const std::future_status starting =
      resuming.wait_for(std::chrono::seconds(10));
  if (starting == std::future_status::ready) {
    EXPECT_EQ(eStateStopped, second_gpu->GetPublicState());
    EXPECT_FALSE(second_gpu->IsStoppedForUser());
    StopAndPull(*m_gpu_sp);
    EXPECT_FALSE(WasInterrupted(*m_cpu_sp));
    EXPECT_FALSE(WasInterrupted(*second_gpu));
    ExpectResumeRefused(m_gpu_sp->Resume());
  }
  gate.set_value();
  resume_thread.join();
  ASSERT_EQ(std::future_status::ready, starting);
  ASSERT_TRUE(error.Success());
  EXPECT_EQ(1, m_cpu_sp->resume_count);
  EXPECT_TRUE(WasInterrupted(*m_cpu_sp));
  EXPECT_TRUE(WasInterrupted(*second_gpu));
  EXPECT_FALSE(WasInterrupted(*m_gpu_sp));
  StopAndPull(*second_gpu, /*interrupted=*/true);
  ExpectResumeRefused(m_gpu_sp->Resume());
  StopAndPull(*m_cpu_sp, /*interrupted=*/true);
  EXPECT_TRUE(m_gpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, InterruptDuringResumeWaitsForAllStarts) {
  m_gpu_sp->AddPreResumeAction(
      [](void *baton) {
        auto &test = *static_cast<TargetGroupRunControlTest *>(baton);
        test.m_cpu_sp->SendAsyncInterrupt();
        EXPECT_FALSE(test.WasInterrupted(*test.m_cpu_sp));
        EXPECT_FALSE(test.WasInterrupted(*test.m_gpu_sp));
        return true;
      },
      static_cast<TargetGroupRunControlTest *>(this));
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  EXPECT_TRUE(WasInterrupted(*m_cpu_sp));
  EXPECT_TRUE(WasInterrupted(*m_gpu_sp));
  EXPECT_FALSE(WasInterrupted(*m_cpu_sp));
  EXPECT_FALSE(WasInterrupted(*m_gpu_sp));
}

TEST_F(TargetGroupRunControlTest, CannotStartOnlyTheReadyMembers) {
  m_gpu_sp->SetRunningUserExpression(true);
  ExpectResumeRefused(m_cpu_sp->Resume());
  EXPECT_EQ(0, m_cpu_sp->resume_count);
  EXPECT_EQ(0, m_gpu_sp->resume_count);
  m_gpu_sp->SetRunningUserExpression(false);
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, FailedCPUStopsAllRunningAccelerators) {
  std::shared_ptr<GroupMemberProcess> second_gpu = AddAccelerator();
  m_cpu_sp->fail_resume = true;
  Status error = m_cpu_sp->Resume();
  EXPECT_STREQ("the process does not resume", error.AsCString());
  ASSERT_TRUE(WasInterrupted(*m_gpu_sp));
  ASSERT_TRUE(WasInterrupted(*second_gpu));
  m_cpu_sp->fail_resume = false;
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  ExpectResumeRefused(m_cpu_sp->Resume());
  StopAndPull(*second_gpu, /*interrupted=*/true);
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, CallbackCannotStartANestedGroupResume) {
  m_gpu_sp->AddPreResumeAction(
      [](void *baton) {
        auto &cpu = *static_cast<Process *>(baton);
        ExpectResumeRefused(cpu.Resume());
        return true;
      },
      static_cast<Process *>(m_cpu_sp.get()));
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
  EXPECT_EQ(1, m_gpu_sp->resume_count);
  EXPECT_EQ(1, m_cpu_sp->resume_count);
}
