//===-- AddressOfTest.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "Plugins/ScriptInterpreter/None/ScriptInterpreterNone.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/Symbol/ClangTestUtils.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Value.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/Platform.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/AddressSpace.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/ConstString.h"
#include "lldb/Utility/Listener.h"
#include "lldb/ValueObject/ValueObjectConstResult.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <cstring>
#include <memory>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::clang_utils;

namespace {
/// A process with three address spaces besides the default one: "generic"
/// (1), where pointers whose type names no address space point; "local" (3),
/// whose pointers reach the default address space through a flat aperture at
/// 0x100000; and "private" (7), which doesn't map to the default address
/// space. Its memory reads as zeros.
struct AddressSpaceProcess : Process {
  AddressSpaceProcess(TargetSP target_sp, ListenerSP listener_sp)
      : Process(target_sp, listener_sp) {
    m_address_spaces = {
        {"generic", 1, /*is_thread_specific=*/false,
         /*flat_aperture=*/std::nullopt, /*is_pointee_default=*/true},
        {"local", 3, /*is_thread_specific=*/false,
         FlatAperture{/*base=*/0x100000, /*size=*/0x1000,
                      /*pointer_unit=*/1}},
        {"private", 7, /*is_thread_specific=*/false},
    };
  }
  llvm::StringRef GetPluginName() override { return "address-space"; }
  bool CanDebug(TargetSP, bool) override { return true; }
  bool IsAlive() override { return true; }
  Status DoDestroy() override { return {}; }
  void RefreshStateAfterStop() override {}
  bool DoUpdateThreadList(ThreadList &, ThreadList &) override { return false; }
  size_t DoReadMemory(const ProcessAddress &, void *buf, size_t size,
                      Status &) override {
    std::memset(buf, 0, size);
    return size;
  }
};

class AddressOfTest : public ::testing::Test {
  SubsystemRAII<FileSystem, HostInfo, platform_linux::PlatformLinux,
                ScriptInterpreterNone>
      m_subsystems;

protected:
  void SetUp() override {
    ArchSpec arch("x86_64-pc-linux");
    Platform::SetHostPlatform(
        platform_linux::PlatformLinux::CreateInstance(true, &arch));
    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);
    PlatformSP platform_sp;
    m_debugger_sp->GetTargetList().CreateTarget(
        *m_debugger_sp, "", arch, eLoadDependentsNo, platform_sp, m_target_sp);
    ASSERT_TRUE(m_target_sp);
    m_process_sp = std::make_shared<AddressSpaceProcess>(
        m_target_sp, Listener::MakeListener("dummy"));
    struct TargetHack : Target {
      void SetProcess(ProcessSP process) { m_process_sp = std::move(process); }
    };
    static_cast<TargetHack *>(m_target_sp.get())->SetProcess(m_process_sp);
    m_holder = std::make_unique<TypeSystemClangHolder>("test");
    m_int = m_holder->GetAST()->GetBasicType(eBasicTypeInt);
  }

  void TearDown() override {
    m_process_sp.reset();
    m_target_sp.reset();
    Debugger::Destroy(m_debugger_sp);
    m_debugger_sp.reset();
    m_holder.reset();
  }

  /// `int` in \a address_space.
  CompilerType IntIn(addr_space_t address_space) {
    llvm::Expected<CompilerType> type =
        m_int.AddAddressSpaceModifier(address_space);
    EXPECT_THAT_EXPECTED(type, llvm::Succeeded());
    return type ? *type : CompilerType();
  }

  /// &x for a value x of type \a type at \a address in \a address_space.
  ValueObjectSP AddressOf(const CompilerType &type, addr_t address,
                          addr_space_t address_space) {
    Value value;
    value.SetValueType(Value::ValueType::LoadAddress);
    value.GetScalar() = address;
    if (address_space != LLDB_DEFAULT_ADDRESS_SPACE_ID)
      value.SetAddressSpaceId(address_space);
    value.SetCompilerType(type);
    ValueObjectSP x = ValueObjectConstResult::Create(m_process_sp.get(), value,
                                                     ConstString("x"));
    Status error;
    ValueObjectSP address_of = x->AddressOf(error);
    EXPECT_TRUE(error.Success()) << error.AsCString();
    return address_of;
  }

  /// Checks that \a pointer has the type \a type_name and the value \a value.
  void ExpectPointer(const ValueObjectSP &pointer, llvm::StringRef type_name,
                     addr_t value) {
    ASSERT_TRUE(pointer);
    EXPECT_EQ(pointer->GetCompilerType().GetTypeName().GetStringRef(),
              type_name);
    EXPECT_EQ(pointer->GetValueAsUnsigned(LLDB_INVALID_ADDRESS), value);
  }

  DebuggerSP m_debugger_sp;
  TargetSP m_target_sp;
  ProcessSP m_process_sp;
  std::unique_ptr<TypeSystemClangHolder> m_holder;
  CompilerType m_int;
};
} // namespace

// The address of a value in the default address space is a plain pointer.
TEST_F(AddressOfTest, DefaultAddressSpace) {
  ExpectPointer(AddressOf(m_int, 0x2000, LLDB_DEFAULT_ADDRESS_SPACE_ID),
                "int *", 0x2000);
}

// A value in the default address space whose type names an address space with
// a flat aperture gets that address space's pointer to it.
TEST_F(AddressOfTest, DefaultAddressSpaceThroughAperture) {
  ExpectPointer(AddressOf(IntIn(3), 0x100040, LLDB_DEFAULT_ADDRESS_SPACE_ID),
                "__attribute__((address_space(3))) int *", 0x40);
}

// The address of a value in another address space points into that address
// space and holds its address there, whether its type names the address
// space or not.
TEST_F(AddressOfTest, OtherAddressSpace) {
  for (addr_space_t address_space : {3, 7}) {
    std::string type_name = "__attribute__((address_space(" +
                            std::to_string(address_space) + "))) int *";
    ExpectPointer(AddressOf(m_int, 0x40, address_space), type_name, 0x40);
    ExpectPointer(AddressOf(IntIn(address_space), 0x40, address_space),
                  type_name, 0x40);
  }
}

// Pointers whose type names no address space already point into the
// process's default pointee address space.
TEST_F(AddressOfTest, DefaultPointeeAddressSpace) {
  ExpectPointer(AddressOf(m_int, 0x40, 1), "int *", 0x40);
  ExpectPointer(AddressOf(IntIn(1), 0x40, 1), "int *", 0x40);
}
