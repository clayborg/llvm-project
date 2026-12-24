//===-- ThreadElfCoreTest.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "Plugins/Process/Utility/ELFLinuxCoreNotes.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/Host.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Utility/ProcessInfo.h"
#include "gtest/gtest.h"

#include <sys/resource.h>
#include <unistd.h>

using namespace lldb_private;

namespace {
struct ElfCoreTest : public testing::Test {
  static void SetUpTestSuite() {
    FileSystem::Initialize();
    HostInfo::Initialize();
  }
  static void TearDownTestSuite() {
    HostInfo::Terminate();
    FileSystem::Terminate();
  }
};
} // namespace

TEST_F(ElfCoreTest, PopulatePrpsInfoTest) {
  ProcessInstanceInfo info;
  ASSERT_TRUE(Host::GetProcessInfo(getpid(), info));
  auto prpsinfo_opt = ELFLinuxPrPsInfo::Populate(info, lldb::eStateRunning);
  ASSERT_TRUE(prpsinfo_opt.has_value());
  ASSERT_EQ(prpsinfo_opt->pr_pid, getpid());
  ASSERT_EQ(prpsinfo_opt->pr_state, 0);
  ASSERT_EQ(prpsinfo_opt->pr_sname, 'R');
  ASSERT_EQ(prpsinfo_opt->pr_zomb, 0);
  int priority = getpriority(PRIO_PROCESS, getpid());
  if (priority == -1)
    ASSERT_EQ(errno, 0);
  ASSERT_EQ(prpsinfo_opt->pr_nice, priority);
  ASSERT_EQ(prpsinfo_opt->pr_flag, 0UL);
  ASSERT_EQ(prpsinfo_opt->pr_uid, getuid());
  ASSERT_EQ(prpsinfo_opt->pr_gid, getgid());
  ASSERT_EQ(prpsinfo_opt->pr_pid, getpid());
  ASSERT_EQ(prpsinfo_opt->pr_ppid, getppid());
  ASSERT_EQ(prpsinfo_opt->pr_pgrp, getpgrp());
  ASSERT_EQ(prpsinfo_opt->pr_sid, getsid(getpid()));
  ASSERT_EQ(std::string{prpsinfo_opt->pr_fname}, "ProcessElfCoreT");
  ASSERT_TRUE(llvm::StringRef(prpsinfo_opt->pr_psargs)
                  .starts_with(info.GetArg0().take_front(
                      sizeof(prpsinfo_opt->pr_psargs) - 1)));
  info.SetArg0("a.out");
  const char *args[] = {"--foo=bar", "--baz=boo", nullptr};
  info.SetArguments(args, false);
  info.GetExecutableFile().SetFile("a.out", FileSpec::Style::native);
  prpsinfo_opt =
      ELFLinuxPrPsInfo::Populate(info, lldb::StateType::eStateStopped);
  ASSERT_TRUE(prpsinfo_opt.has_value());
  ASSERT_EQ(prpsinfo_opt->pr_pid, getpid());
  ASSERT_EQ(prpsinfo_opt->pr_state, 3);
  ASSERT_EQ(prpsinfo_opt->pr_sname, 'T');
  ASSERT_EQ(std::string{prpsinfo_opt->pr_fname}, "a.out");
  ASSERT_FALSE(std::string{prpsinfo_opt->pr_psargs}.empty());
  ASSERT_EQ(std::string{prpsinfo_opt->pr_psargs}, "a.out --foo=bar --baz=boo");
}

TEST_F(ElfCoreTest, PrPsInfoRealIDs) {
  // A remote stub may provide only the real IDs or only the effective IDs.
  ProcessInstanceInfo info;
  info.SetUserID(123);
  info.SetGroupID(456);
  auto note = ELFLinuxPrPsInfo::Populate(info, lldb::eStateStopped);
  ASSERT_TRUE(note);
  EXPECT_EQ(note->pr_uid, 123u);
  EXPECT_EQ(note->pr_gid, 456u);

  ProcessInstanceInfo effective_only;
  effective_only.SetEffectiveUserID(123);
  effective_only.SetEffectiveGroupID(456);
  note = ELFLinuxPrPsInfo::Populate(effective_only, lldb::eStateStopped);
  ASSERT_TRUE(note);
  EXPECT_EQ(note->pr_uid, 0u);
  EXPECT_EQ(note->pr_gid, 0u);
}

TEST_F(ElfCoreTest, PrPsInfoCommandLine) {
  ProcessInstanceInfo info;
  auto note = ELFLinuxPrPsInfo::Populate(info, lldb::eStateStopped);
  ASSERT_TRUE(note);
  EXPECT_STREQ(note->pr_psargs, "");

  info.SetArg0(std::string(100, 'x'));
  note = ELFLinuxPrPsInfo::Populate(info, lldb::eStateStopped);
  ASSERT_TRUE(note);
  EXPECT_EQ(note->pr_psargs[sizeof(note->pr_psargs) - 1], '\0');
  EXPECT_EQ(llvm::StringRef(note->pr_psargs), std::string(79, 'x'));
}

TEST_F(ElfCoreTest, PopulatePrStatusTest) {
  ProcessInstanceInfo info;
  info.SetParentProcessID(10);
  info.SetProcessGroupID(20);
  info.SetProcessSessionID(30);
  auto status = ELFLinuxPrStatus::Populate(info, /*tid=*/42, /*signo=*/5);
  EXPECT_EQ(status.si_signo, 5);
  EXPECT_EQ(status.si_code, 0);
  EXPECT_EQ(status.si_errno, 0);
  EXPECT_EQ(status.pr_cursig, 5);
  EXPECT_EQ(status.pr_sigpend, 0UL);
  EXPECT_EQ(status.pr_sighold, 0UL);
  EXPECT_EQ(status.pr_pid, 42u);
  EXPECT_EQ(status.pr_ppid, 10u);
  EXPECT_EQ(status.pr_pgrp, 20u);
  EXPECT_EQ(status.pr_sid, 30u);
}
