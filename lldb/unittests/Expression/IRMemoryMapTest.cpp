//===-- IRMemoryMapTest.cpp -----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Expression/IRMemoryMap.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "TestingSupport/SubsystemRAII.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/MemoryRegionInfo.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/DataExtractor.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <map>
#include <optional>

using namespace lldb_private;
using namespace lldb;

namespace {

/// A process whose memory in every address space holds a known pattern, and
/// that records the reads and writes it gets.
class AddressSpaceProcess : public Process {
public:
  AddressSpaceProcess(TargetSP target_sp, ListenerSP listener_sp)
      : Process(target_sp, listener_sp) {
    m_address_spaces.push_back({"AS-3", 3, /*is_thread_specific=*/false});
    m_address_spaces.push_back({"AS-5", 5, /*is_thread_specific=*/false});
  }

  bool CanDebug(TargetSP target, bool plugin_specified_by_name) override {
    return true;
  }
  Status DoDestroy() override { return {}; }
  void RefreshStateAfterStop() override {}
  bool DoUpdateThreadList(ThreadList &old_thread_list,
                          ThreadList &new_thread_list) override {
    return false;
  }
  llvm::StringRef GetPluginName() override { return "AddressSpaceProcess"; }

  /// The byte at \p addr in address space \p space.
  static uint8_t PatternByte(addr_t addr, uint64_t space) {
    return static_cast<uint8_t>(addr * 3 + space * 64);
  }

  // Reads in other address spaces are recorded; default reads are counted.
  size_t DoReadMemory(const ProcessAddress &addr, void *buf, size_t size,
                      Status &error) override {
    uint64_t space = 0;
    if (addr.IsInDefaultAddressSpace()) {
      ++default_reads;
    } else {
      last_read_addr = addr.GetValue();
      last_read_space = addr.GetAddressSpace();
      last_read_size = size;
      space = addr.GetAddressSpace() + space_bias;
    }
    for (size_t i = 0; i < size; ++i)
      static_cast<uint8_t *>(buf)[i] = PatternByte(addr.GetValue() + i, space);
    return size;
  }

  // Count each default read the map makes, not the cache's line reads.
  bool ShouldUseMemoryCache(const ProcessAddress &) override { return false; }

  size_t DoWriteMemory(addr_t addr, const void *buf, size_t size,
                       Status &error) override {
    for (size_t i = 0; i < size; ++i)
      written[addr + i] = static_cast<const uint8_t *>(buf)[i];
    return size;
  }

  int default_reads = 0;
  std::optional<addr_t> last_read_addr;
  std::optional<uint64_t> last_read_space;
  size_t last_read_size = 0;
  /// Added to the address space when making the pattern, to change what the
  /// memory holds between reads.
  uint64_t space_bias = 0;
  std::map<addr_t, uint8_t> written;
};

class IRMemoryMapTest : public ::testing::Test {
public:
  void SetUp() override {
    FileSystem::Initialize();
    HostInfo::Initialize();
    platform_linux::PlatformLinux::Initialize();

    ArchSpec arch("x86_64-pc-linux");
    Platform::SetHostPlatform(
        platform_linux::PlatformLinux::CreateInstance(true, &arch));
    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);
    PlatformSP platform_sp;
    m_debugger_sp->GetTargetList().CreateTarget(
        *m_debugger_sp, "", arch, eLoadDependentsNo, platform_sp, m_target_sp);
    ASSERT_TRUE(m_target_sp);

    auto process_sp = std::make_shared<AddressSpaceProcess>(
        m_target_sp, Listener::MakeListener("test-listener"));
    process_sp->SetCanJIT(false);
    struct TargetHack : public Target {
      void SetProcess(ProcessSP process) { m_process_sp = process; }
    };
    static_cast<TargetHack *>(m_target_sp.get())->SetProcess(process_sp);
    m_process = process_sp.get();
  }

  void TearDown() override {
    m_target_sp.reset();
    Debugger::Destroy(m_debugger_sp);
    m_debugger_sp.reset();
    platform_linux::PlatformLinux::Terminate();
    HostInfo::Terminate();
    FileSystem::Terminate();
  }

protected:
  DebuggerSP m_debugger_sp;
  TargetSP m_target_sp;
  AddressSpaceProcess *m_process = nullptr;
};

} // namespace

TEST_F(IRMemoryMapTest, AliasReadsItsAddressSpace) {
  IRMemoryMap map(m_target_sp);
  llvm::Expected<addr_t> alias =
      map.MallocAlias(ProcessAddress(0x34, /*addr_space=*/5), 8);
  ASSERT_THAT_EXPECTED(alias, llvm::Succeeded());

  uint8_t bytes[4] = {};
  Status error;
  map.ReadMemory(bytes, *alias + 2, sizeof(bytes), error);
  ASSERT_TRUE(error.Success()) << error.AsCString();
  EXPECT_EQ(m_process->last_read_addr, addr_t(0x36));
  EXPECT_EQ(m_process->last_read_space, uint64_t(5));
  EXPECT_EQ(m_process->last_read_size, sizeof(bytes));
  for (size_t i = 0; i < sizeof(bytes); ++i)
    EXPECT_EQ(bytes[i], AddressSpaceProcess::PatternByte(0x36 + i, 5));
  EXPECT_EQ(m_process->default_reads, 0);
}

TEST_F(IRMemoryMapTest, AliasMemoryDataIsCurrent) {
  IRMemoryMap map(m_target_sp);
  llvm::Expected<addr_t> alias =
      map.MallocAlias(ProcessAddress(0x100, /*addr_space=*/3), 4);
  ASSERT_THAT_EXPECTED(alias, llvm::Succeeded());

  for (uint64_t bias : {0, 1}) {
    m_process->space_bias = bias;
    DataExtractor data;
    Status error;
    map.GetMemoryData(data, *alias, 4, error);
    ASSERT_TRUE(error.Success()) << error.AsCString();
    ASSERT_EQ(data.GetByteSize(), 4u);
    EXPECT_EQ(data.GetDataStart()[1],
              AddressSpaceProcess::PatternByte(0x101, 3 + bias));
  }
}

TEST_F(IRMemoryMapTest, AliasWritesOnlyTheDefaultAddressSpace) {
  IRMemoryMap map(m_target_sp);
  const uint8_t bytes[2] = {0xab, 0xcd};

  llvm::Expected<addr_t> other =
      map.MallocAlias(ProcessAddress(0x34, /*addr_space=*/5), 4);
  ASSERT_THAT_EXPECTED(other, llvm::Succeeded());
  Status error;
  map.WriteMemory(*other, bytes, sizeof(bytes), error);
  EXPECT_TRUE(error.Fail());
  EXPECT_TRUE(m_process->written.empty());

  llvm::Expected<addr_t> plain = map.MallocAlias(ProcessAddress(0x2000), 4);
  ASSERT_THAT_EXPECTED(plain, llvm::Succeeded());
  map.WriteMemory(*plain + 1, bytes, sizeof(bytes), error);
  ASSERT_TRUE(error.Success()) << error.AsCString();
  EXPECT_EQ(m_process->written[0x2001], 0xab);
  EXPECT_EQ(m_process->written[0x2002], 0xcd);
}

TEST_F(IRMemoryMapTest, FreedAliasNoLongerMapsMemory) {
  IRMemoryMap map(m_target_sp);
  llvm::Expected<addr_t> alias =
      map.MallocAlias(ProcessAddress(0x34, /*addr_space=*/5), 4);
  ASSERT_THAT_EXPECTED(alias, llvm::Succeeded());

  Status error;
  map.Free(*alias, error);
  ASSERT_TRUE(error.Success()) << error.AsCString();

  // With the alias gone, the address is plain process memory again.
  uint8_t byte = 0;
  map.ReadMemory(&byte, *alias, 1, error);
  EXPECT_EQ(m_process->default_reads, 1);
  EXPECT_FALSE(m_process->last_read_addr.has_value());
}

TEST_F(IRMemoryMapTest, PointerToAliasIsWrittenUnchanged) {
  IRMemoryMap map(m_target_sp);
  llvm::Expected<addr_t> alias =
      map.MallocAlias(ProcessAddress(0x34, /*addr_space=*/5), 4);
  ASSERT_THAT_EXPECTED(alias, llvm::Succeeded());
  llvm::Expected<addr_t> slot =
      map.Malloc(8, 8, ePermissionsReadable | ePermissionsWritable,
                 IRMemoryMap::eAllocationPolicyHostOnly, /*zero_memory=*/true);
  ASSERT_THAT_EXPECTED(slot, llvm::Succeeded());

  Status error;
  map.WritePointerToMemory(*slot, *alias, error);
  ASSERT_TRUE(error.Success()) << error.AsCString();
  addr_t pointer = LLDB_INVALID_ADDRESS;
  map.ReadPointerFromMemory(&pointer, *slot, error);
  ASSERT_TRUE(error.Success()) << error.AsCString();
  EXPECT_EQ(pointer, *alias);
}

namespace {

/// A process that reports CanJIT() = false and IsAlive() = true, with a
/// GetMemoryRegionInfo that succeeds for the first region but fails beyond
/// it (mimicking targets like WebAssembly).
class NoJITProcess : public Process {
public:
  NoJITProcess(TargetSP target_sp, ListenerSP listener_sp)
      : Process(target_sp, listener_sp) {
    SetCanJIT(false);
  }

  bool CanDebug(TargetSP target, bool plugin_specified_by_name) override {
    return true;
  }
  Status DoDestroy() override { return {}; }
  void RefreshStateAfterStop() override {}
  size_t DoReadMemory(const ProcessAddress &process_addr, void *buf,
                      size_t size, Status &error) override {
    return 0;
  }
  bool DoUpdateThreadList(ThreadList &old_thread_list,
                          ThreadList &new_thread_list) override {
    return false;
  }
  llvm::StringRef GetPluginName() override { return "no-jit-process"; }

  bool IsAlive() override { return true; }

  Status DoGetMemoryRegionInfo(addr_t load_addr,
                               MemoryRegionInfo &range_info) override {
    // Report the first region, but fail for anything beyond it. This
    // simulates a target whose address space is not fully queryable.
    if (load_addr < 0x10000) {
      range_info.GetRange().SetRangeBase(0);
      range_info.GetRange().SetByteSize(0x10000);
      range_info.SetReadable(MemoryRegionInfo::eYes);
      range_info.SetWritable(MemoryRegionInfo::eYes);
      range_info.SetExecutable(MemoryRegionInfo::eNo);
      return Status();
    }
    return Status::FromErrorString(
        "memory region info unavailable past linear memory");
  }
};

/// Expose the protected GetProcessWP so we can inject a mock process.
class TestIRMemoryMap : public IRMemoryMap {
public:
  using IRMemoryMap::IRMemoryMap;
  void SetProcess(ProcessSP process_sp) { GetProcessWP() = process_sp; }
};

class IRMemoryMapNoJITTest : public ::testing::Test {
public:
  SubsystemRAII<FileSystem, HostInfo, platform_linux::PlatformLinux> subsystem;
};

} // namespace

// Verify that FindSpace handles partial memory region coverage gracefully.
TEST_F(IRMemoryMapNoJITTest, FindSpacePartialRegionCoverage) {
  ArchSpec arch("i386-pc-linux");
  Platform::SetHostPlatform(
      platform_linux::PlatformLinux::CreateInstance(true, &arch));

  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);

  TargetSP target_sp;
  PlatformSP platform_sp;
  Status error = debugger_sp->GetTargetList().CreateTarget(
      *debugger_sp, "", arch, eLoadDependentsNo, platform_sp, target_sp);
  ASSERT_TRUE(target_sp);

  ListenerSP listener_sp(Listener::MakeListener("test"));
  auto process_sp = std::make_shared<NoJITProcess>(target_sp, listener_sp);
  ASSERT_TRUE(process_sp);
  ASSERT_FALSE(process_sp->CanJIT());
  ASSERT_TRUE(process_sp->IsAlive());

  TestIRMemoryMap memory_map(target_sp);
  memory_map.SetProcess(process_sp);

  // FindSpace treats the remaining address space as unmapped.
  auto addr_or_err =
      memory_map.Malloc(1024, 8, ePermissionsReadable | ePermissionsWritable,
                        IRMemoryMap::eAllocationPolicyHostOnly, false);
  ASSERT_THAT_EXPECTED(addr_or_err, llvm::Succeeded());
  EXPECT_NE(*addr_or_err, LLDB_INVALID_ADDRESS);
  // The allocation must not overlap with the inferior's mapped region
  // [0, 0x10000).
  EXPECT_GE(*addr_or_err, 0x10000ULL);

  // A second allocation should also succeed and not overlap.
  auto addr2_or_err =
      memory_map.Malloc(2048, 8, ePermissionsReadable | ePermissionsWritable,
                        IRMemoryMap::eAllocationPolicyHostOnly, false);
  ASSERT_THAT_EXPECTED(addr2_or_err, llvm::Succeeded());
  EXPECT_NE(*addr2_or_err, LLDB_INVALID_ADDRESS);
  EXPECT_NE(*addr_or_err, *addr2_or_err);

  Debugger::Destroy(debugger_sp);
}
