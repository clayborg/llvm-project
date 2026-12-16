//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Target/TargetGroup.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/DebuggerEvents.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Interpreter/CommandInterpreter.h"
#include "lldb/Interpreter/CommandReturnObject.h"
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
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <atomic>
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

/// A register context without registers, which is enough for a thread to have
/// a frame, as deciding whether a stop should stop needs.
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

/// A thread that stops for the signal that the test gives it.
class GroupMemberThread : public Thread {
public:
  using Thread::Thread;
  ~GroupMemberThread() override { DestroyThread(); }

  /// Keep the thread from running, as a resume that runs another thread
  /// alone does.
  void Suspend() { SetTemporaryResumeState(eStateSuspended); }

  /// Give the thread the stop info of a stop before the next one.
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
    in_stop_info = true;
    if (stop_info_gate.valid())
      stop_info_gate.wait();
    SetStopInfo(StopInfo::CreateStopReasonWithSignal(*this, stop_signal));
    return true;
  }

  int stop_signal = LLDB_INVALID_SIGNAL_NUMBER;
  /// Set by the test to hold the computation of the thread's stop reason.
  std::shared_future<void> stop_info_gate;
  std::atomic<bool> in_stop_info = false;
};

/// A process that the test resumes and stops. It has no private state thread:
/// the test delivers its stops, and nothing answers an interrupt.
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
    in_resume = true;
    if (resume_gate.valid())
      resume_gate.wait();
    SetPrivateState(eStateRunning);
    SetPublicState(eStateRunning, /*restarted=*/false);
    return {};
  }

  /// Stop, and broadcast the stop as the private state thread would. A
  /// \p restarted stop is one that LLDB continued, as it does after a false
  /// breakpoint condition.
  void DeliverStop(bool interrupted = false, bool restarted = false) {
    SetPrivateState(eStateStopped);
    EventSP event_sp = GetStopEventForStopID(GetLastNaturalStopID());
    ProcessEventData::SetUpdateStateOnRemoval(event_sp.get());
    ProcessEventData::SetInterruptedInEvent(event_sp.get(), interrupted);
    ProcessEventData::SetRestartedInEvent(event_sp.get(), restarted);
    BroadcastEvent(event_sp);
  }

  /// The state as the process's consumers see it. Without a private state
  /// thread, GetState() returns the private state.
  StateType GetPublicState() { return m_public_state.GetValue(); }

  /// Set by the test to keep DoResume from returning.
  std::shared_future<void> resume_gate;
  std::atomic<bool> in_resume = false;
  std::atomic<int> resume_count = 0;
  /// Set by the test to make DoResume fail.
  std::atomic<bool> fail_resume = false;
};

/// A CPU process and an accelerator process in a group with run control.
class TargetGroupRunControlTest : public TargetGroupTest {
public:
  void SetUp() override {
    TargetGroupTest::SetUp();
    // A warning finds its debugger in the list of debuggers.
    std::call_once(TestUtilities::g_debugger_initialize_flag,
                   [] { Debugger::Initialize(nullptr); });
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
    SetRunControl(true);

    auto group_sp =
        m_debugger_sp->GetTargetGroupList()
            .CreateTargetGroup<TargetGroupCPUAndAccelerators>("run control");
    ASSERT_TRUE(group_sp);
    ASSERT_THAT_ERROR(
        group_sp->AddTarget(m_cpu_target_sp, TargetGroup::Role::CPU),
        llvm::Succeeded());
    ASSERT_THAT_ERROR(
        group_sp->AddTarget(m_gpu_target_sp, TargetGroup::Role::Accelerator),
        llvm::Succeeded());

    m_warning_listener_sp = Listener::MakeListener("warning-listener");
    m_warning_listener_sp->StartListeningForEvents(
        &m_debugger_sp->GetBroadcaster(), lldb::eBroadcastBitWarning);
  }

  void TearDown() override {
    m_cpu_sp.reset();
    m_gpu_sp.reset();
    Debugger::Destroy(m_debugger_sp);
    TargetGroupTest::TearDown();
  }

  /// Pull the events of \p process off the test's listener, which delivers
  /// them, until \p process is stopped for its consumers.
  void PullEventsUntilStopped(GroupMemberProcess &process) {
    while (process.GetPublicState() != eStateStopped) {
      EventSP event_sp;
      ASSERT_TRUE(m_listener_sp->GetEventForBroadcaster(
          &process, event_sp, std::chrono::seconds(10)));
    }
  }

  /// Stop \p process and deliver its stop on this thread.
  void StopAndPull(GroupMemberProcess &process, bool interrupted = false) {
    process.DeliverStop(interrupted);
    PullEventsUntilStopped(process);
  }

  /// Resume \p process without its group.
  void ResumeAlone(GroupMemberProcess &process) {
    SetRunControl(false);
    ASSERT_TRUE(process.Resume().Success());
    SetRunControl(true);
  }

  static void ExpectResumeRefused(const Status &error) {
    EXPECT_STREQ("cannot resume while the target group is stopping or "
                 "resuming its targets",
                 error.AsCString());
  }

  /// The message of the next warning, or an empty string.
  std::string GetNextWarning() {
    EventSP event_sp;
    if (!m_warning_listener_sp->GetEvent(event_sp, std::chrono::seconds(0)))
      return {};
    const DiagnosticEventData *data =
        DiagnosticEventData::GetEventDataFromEvent(event_sp.get());
    return data ? data->GetMessage() : std::string();
  }

  static void SetInterruptTimeout(Process &process, const char *seconds) {
    ASSERT_TRUE(process
                    .SetPropertyValue(nullptr, eVarSetOperationAssign,
                                      "interrupt-timeout", seconds)
                    .Success());
  }

  /// Wait for up to ten seconds until \p predicate is true.
  static bool WaitFor(llvm::function_ref<bool()> predicate) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!predicate()) {
      if (std::chrono::steady_clock::now() > deadline)
        return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
  }

  /// Turn the group's run control on or off. The group reads the setting of
  /// its CPU target.
  void SetRunControl(bool enabled) {
    ASSERT_TRUE(m_cpu_target_sp
                    ->SetPropertyValue(nullptr, eVarSetOperationAssign,
                                       "group-synchronize-peers",
                                       enabled ? "true" : "false")
                    .Success());
  }

  /// Wait until the group interrupts \p process. Without a private state
  /// thread, an interrupt is an event on the test's listener.
  bool WaitUntilInterrupted(Process &process) {
    EventSP event_sp;
    return m_listener_sp->GetEventForBroadcasterWithType(
        &process, Process::eBroadcastBitInterrupt, event_sp,
        std::chrono::seconds(10));
  }

  /// Whether the group has interrupted \p process, without waiting. The
  /// group sends its interrupts before the call that sends them returns.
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
    auto group_sp =
        m_cpu_target_sp
            ->GetFirstTargetGroupOfType<TargetGroupCPUAndAccelerators>();
    EXPECT_THAT_ERROR(
        group_sp->AddTarget(target_sp, TargetGroup::Role::Accelerator),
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

  DebuggerSP m_debugger_sp;
  TargetSP m_cpu_target_sp;
  TargetSP m_gpu_target_sp;
  ListenerSP m_listener_sp;
  ListenerSP m_warning_listener_sp;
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
  m_debugger_sp->GetTargetList().SetSelectedTarget(m_gpu_target_sp);

  // The CPU's stop interrupts the accelerator, without waiting for it.
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WaitUntilInterrupted(*m_gpu_sp));

  // The accelerator has not stopped yet: no resume, and another interrupt.
  ExpectResumeRefused(m_cpu_sp->Resume());
  EXPECT_TRUE(WaitUntilInterrupted(*m_gpu_sp));

  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  EXPECT_EQ("", GetNextWarning());
  // The target that stopped the group is selected.
  EXPECT_EQ(m_cpu_target_sp,
            m_debugger_sp->GetTargetList().GetSelectedTarget());

  // Now the group resumes.
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, SuspendedThreadsKeepTheirEarlierStops) {
  // Threads that were suspended during the resume still have the stops of an
  // earlier stop: a breakpoint, and a SIGSTOP, which an interrupt also shows
  // as. Only the thread that ran shows the target sync.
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
  ASSERT_TRUE(WaitUntilInterrupted(*m_gpu_sp));
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);

  EXPECT_EQ(eStopReasonBreakpoint, breakpoint_sp->GetStopReason());
  EXPECT_EQ(eStopReasonSignal, signal_sp->GetStopReason());
  EXPECT_EQ(eStopReasonTargetSync, interrupted_sp->GetStopReason());
}

TEST_F(TargetGroupRunControlTest, FaultWinsOverGroupInterrupt) {
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  auto interrupted_sp = AddThread(*m_gpu_sp, "SIGSTOP");
  auto faulting_sp = AddThread(*m_gpu_sp, "SIGSEGV");
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WaitUntilInterrupted(*m_gpu_sp));

  // Even with the interrupt flag set, a fault on another thread means the
  // process has its own reason to stop. Leave both threads' reasons intact.
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  EXPECT_EQ(eStopReasonSignal, interrupted_sp->GetStopReason());
  EXPECT_EQ(eStopReasonSignal, faulting_sp->GetStopReason());
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, ResumeIsRefusedWhileAPeerPublishesItsStop) {
  // The accelerator's interrupted stop is delivered on another thread, which
  // holds while it labels the stop past the accelerator's timeout. The group
  // still waits for the accelerator: a resume of the CPU then would leave the
  // accelerator stopped.
  SetInterruptTimeout(*m_gpu_sp, "0");
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  std::shared_ptr<GroupMemberThread> thread_sp =
      AddThread(*m_gpu_sp, "SIGSTOP");
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WaitUntilInterrupted(*m_gpu_sp));

  std::promise<void> gate;
  thread_sp->stop_info_gate = gate.get_future().share();
  m_gpu_sp->DeliverStop(/*interrupted=*/true);
  std::thread gpu_thread([this] { PullEventsUntilStopped(*m_gpu_sp); });
  const bool labeling = WaitFor([&] { return thread_sp->in_stop_info.load(); });
  Status refused = m_cpu_sp->Resume();
  gate.set_value();
  gpu_thread.join();

  ASSERT_TRUE(labeling);
  ExpectResumeRefused(refused);
  EXPECT_EQ("", GetNextWarning());
  EXPECT_EQ(eStopReasonTargetSync, thread_sp->GetStopReason());
  // Now the group resumes both processes.
  const int gpu_resumes = m_gpu_sp->resume_count;
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
  EXPECT_EQ(gpu_resumes + 1, m_gpu_sp->resume_count.load());
}

TEST_F(TargetGroupRunControlTest, PeerEvaluatingAnExpressionIsNotInterrupted) {
  // The accelerator evaluates an expression, such as a breakpoint condition,
  // when the CPU stops. An interrupt would make the expression fail, so
  // neither the group stop nor a refused resume sends one until the
  // expression is done.
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  m_gpu_sp->SetRunningUserExpression(true);
  StopAndPull(*m_cpu_sp);
  ExpectResumeRefused(m_cpu_sp->Resume());
  EXPECT_FALSE(WasInterrupted(*m_gpu_sp));

  m_gpu_sp->SetRunningUserExpression(false);
  ExpectResumeRefused(m_cpu_sp->Resume());
  EXPECT_TRUE(WasInterrupted(*m_gpu_sp));
}

TEST_F(TargetGroupRunControlTest,
       PeerRestartedByAFalseConditionIsInterruptedAgain) {
  // The accelerator's stop restarts it, as a false breakpoint condition does,
  // after the CPU's stop interrupted it. That interrupt reached a stopped
  // process, so the group interrupts the accelerator again.
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WaitUntilInterrupted(*m_gpu_sp));

  m_gpu_sp->DeliverStop(/*interrupted=*/false, /*restarted=*/true);
  EventSP event_sp;
  ASSERT_TRUE(m_listener_sp->GetEventForBroadcasterWithType(
      m_gpu_sp.get(), Process::eBroadcastBitStateChanged, event_sp,
      std::chrono::seconds(10)));
  EXPECT_TRUE(WaitUntilInterrupted(*m_gpu_sp));
  EXPECT_FALSE(m_gpu_sp->IsStoppedForUser());
}

TEST_F(TargetGroupRunControlTest, DisablingRunControlForgetsPendingStops) {
  // The user turns run control off while the group waits for the
  // accelerator, resumes both processes on their own, and turns run control
  // back on. The accelerator's next stop is a stop of its own and stops the
  // group.
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WaitUntilInterrupted(*m_gpu_sp));

  SetRunControl(false);
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  ASSERT_TRUE(m_gpu_sp->Resume().Success());
  SetRunControl(true);

  StopAndPull(*m_gpu_sp);
  EXPECT_TRUE(WaitUntilInterrupted(*m_cpu_sp));
}

TEST_F(TargetGroupRunControlTest, PeerThatLeavesTheGroupNoLongerBlocksResume) {
  // The first accelerator leaves the group while the group waits for it. The
  // group resumes without it.
  std::shared_ptr<GroupMemberProcess> second_gpu_sp = AddAccelerator();
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WaitUntilInterrupted(*second_gpu_sp));
  StopAndPull(*second_gpu_sp, /*interrupted=*/true);

  ASSERT_TRUE(m_cpu_target_sp
                  ->GetFirstTargetGroupOfType<TargetGroupCPUAndAccelerators>()
                  ->RemoveTarget(m_gpu_target_sp));
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
  EXPECT_EQ("", GetNextWarning());
}

TEST_F(TargetGroupRunControlTest, PeerThatStopsOnItsOwnKeepsItsStopReason) {
  // Two accelerators stop at the same time. The first one's stop interrupts
  // the CPU and the second accelerator, whose own stop then arrives. Its
  // SIGSTOP looks like the group's interrupt, but the interrupt did not cause
  // the stop, so the stop is not a target sync.
  std::shared_ptr<GroupMemberProcess> second_gpu_sp = AddAccelerator();
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  std::shared_ptr<GroupMemberThread> thread_sp =
      AddThread(*second_gpu_sp, "SIGSTOP");

  m_gpu_sp->DeliverStop();
  second_gpu_sp->DeliverStop();
  PullEventsUntilStopped(*m_gpu_sp);
  ASSERT_TRUE(WaitUntilInterrupted(*m_cpu_sp));
  ASSERT_TRUE(WaitUntilInterrupted(*second_gpu_sp));
  PullEventsUntilStopped(*second_gpu_sp);
  StopAndPull(*m_cpu_sp, /*interrupted=*/true);

  EXPECT_EQ(eStopReasonSignal, thread_sp->GetStopReason());
  EXPECT_EQ("", GetNextWarning());
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, PeerThatDoesNotStopInTimeIsLeftRunning) {
  // The accelerator does not stop within its timeout. The next resume warns
  // about it and resumes the CPU alone.
  SetInterruptTimeout(*m_gpu_sp, "0");
  ASSERT_TRUE(m_cpu_sp->Resume().Success());
  StopAndPull(*m_cpu_sp);
  ASSERT_TRUE(WaitUntilInterrupted(*m_gpu_sp));

  const int gpu_resumes = m_gpu_sp->resume_count;
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
  EXPECT_EQ("target #1 did not stop with its target group within 0 seconds",
            GetNextWarning());
  EXPECT_EQ(gpu_resumes, m_gpu_sp->resume_count.load());
}

TEST_F(TargetGroupRunControlTest,
       PeerThatStopsDuringAResumeIsNotResumedAndStopsTheGroup) {
  // A second accelerator runs on its own before the group resume, and stops
  // while the group resume holds in the first accelerator's resume. Its stop
  // interrupts the others when the resume ends.
  std::shared_ptr<GroupMemberProcess> second_gpu_sp = AddAccelerator();
  ResumeAlone(*second_gpu_sp);
  std::promise<void> gate;
  m_gpu_sp->resume_gate = gate.get_future().share();
  Status error;
  std::thread resume_thread([&] { error = m_cpu_sp->Resume(); });
  const bool in_resume = WaitFor([&] { return m_gpu_sp->in_resume.load(); });
  // The run lock is already taken, even though no running event has arrived.
  EXPECT_EQ(eStateStopped, m_gpu_sp->GetPublicState());
  EXPECT_FALSE(m_gpu_sp->IsStoppedForUser());
  const int resume_count = second_gpu_sp->resume_count;
  StopAndPull(*second_gpu_sp);
  gate.set_value();
  resume_thread.join();
  ASSERT_TRUE(in_resume);

  ASSERT_TRUE(WaitUntilInterrupted(*m_cpu_sp));
  ASSERT_TRUE(WaitUntilInterrupted(*m_gpu_sp));
  StopAndPull(*m_cpu_sp, /*interrupted=*/true);
  StopAndPull(*m_gpu_sp, /*interrupted=*/true);

  EXPECT_TRUE(error.Success());
  EXPECT_EQ(resume_count, second_gpu_sp->resume_count.load());
  EXPECT_TRUE(second_gpu_sp->IsStoppedForUser());
}

TEST_F(TargetGroupRunControlTest, FailedResumeInterruptsOnlyThePeersItResumed) {
  // The CPU, which resumes last, fails to resume after the accelerator
  // resumed. The group interrupts the accelerator again, and refuses a resume
  // until the accelerator has stopped. A second accelerator that already ran
  // on its own keeps running.
  std::shared_ptr<GroupMemberProcess> second_gpu_sp = AddAccelerator();
  ResumeAlone(*second_gpu_sp);
  m_cpu_sp->fail_resume = true;
  Status error = m_cpu_sp->Resume();
  EXPECT_STREQ("the process does not resume", error.AsCString());
  ASSERT_TRUE(WaitUntilInterrupted(*m_gpu_sp));
  EXPECT_FALSE(WasInterrupted(*second_gpu_sp));

  m_cpu_sp->fail_resume = false;
  ExpectResumeRefused(m_cpu_sp->Resume());

  StopAndPull(*m_gpu_sp, /*interrupted=*/true);
  EXPECT_TRUE(m_cpu_sp->Resume().Success());
}

TEST_F(TargetGroupRunControlTest, CallbackCannotStartANestedGroupResume) {
  // The GPU resumes first. Its callback tries to start the still-stopped CPU.
  struct Callback {
    Process &cpu;
    Status result;
  } callback{*m_cpu_sp, {}};
  m_gpu_sp->AddPreResumeAction(
      [](void *baton) {
        auto &callback = *static_cast<Callback *>(baton);
        callback.result = callback.cpu.Resume();
        return true;
      },
      &callback);

  EXPECT_TRUE(m_cpu_sp->Resume().Success());
  ExpectResumeRefused(callback.result);
  EXPECT_EQ(1, m_gpu_sp->resume_count.load());
  EXPECT_EQ(1, m_cpu_sp->resume_count.load());
}
