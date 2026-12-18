//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/Value.h"
#include "Plugins/Platform/MacOSX/PlatformMacOSX.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/Symbol/ClangTestUtils.h"

#include "lldb/Utility/DataExtractor.h"

#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb_private::clang_utils;

TEST(ValueTest, GetValueAsData) {
  SubsystemRAII<FileSystem, HostInfo, PlatformMacOSX> subsystems;
  auto holder = std::make_unique<clang_utils::TypeSystemClangHolder>("test");
  auto *clang = holder->GetAST();

  Value v(Scalar(42));
  DataExtractor extractor;

  // no compiler type
  Status status = v.GetValueAsData(nullptr, extractor, nullptr);
  ASSERT_TRUE(status.Fail());

  // with compiler type
  v.SetCompilerType(clang->GetBasicType(lldb::BasicType::eBasicTypeChar));

  status = v.GetValueAsData(nullptr, extractor, nullptr);
  ASSERT_TRUE(status.Success());
}

TEST(ValueTest, UndefinedBytes) {
  Value v;
  const uint8_t known[] = {1, 2};
  v.SetBytes(known, sizeof(known));
  v.AppendUndefinedBytesToHostBuffer(2);
  v.AppendBytes(known, sizeof(known));

  // Bytes 2 and 3 are unknown and read as zero.
  ASSERT_EQ(v.GetBuffer().GetByteSize(), 6u);
  EXPECT_EQ(v.GetBuffer().GetBytes()[2], 0);
  EXPECT_FALSE(v.HasUndefinedBytes(0, 2));
  EXPECT_TRUE(v.HasUndefinedBytes(1, 2));
  EXPECT_TRUE(v.AreAllBytesUndefined(2, 2));
  EXPECT_FALSE(v.AreAllBytesUndefined(1, 2));
  EXPECT_FALSE(v.HasUndefinedBytes(4, 2));

  // Touching ranges merge.
  v.SetBytesUndefined(4, 1);
  EXPECT_TRUE(v.AreAllBytesUndefined(2, 3));

  // Copies keep the unknown bytes.
  Value copy(v);
  EXPECT_TRUE(copy.AreAllBytesUndefined(2, 3));
  Value assigned;
  assigned = v;
  EXPECT_TRUE(assigned.AreAllBytesUndefined(2, 3));

  // A member's unknown bytes are relative to the member.
  Value member;
  member.SetUndefinedBytesFrom(v, 3, 3);
  EXPECT_TRUE(member.AreAllBytesUndefined(0, 2));
  EXPECT_FALSE(member.HasUndefinedBytes(2, 1));

  // Shrinking the buffer drops unknown bytes past its end.
  v.ResizeData(3);
  EXPECT_TRUE(v.AreAllBytesUndefined(2, 1));
  EXPECT_FALSE(v.HasUndefinedBytes(3, 2));

  v.ClearUndefinedBytes();
  EXPECT_FALSE(v.HasUndefinedBytes(0, 3));
}
