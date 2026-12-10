//===-- AddressSpaceTest.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/AddressSpace.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace llvm;

// The pointee flag is sent only when set, and a reply without it reads as
// unset, so servers that don't know the flag still interoperate.
TEST(AddressSpaceInfoTest, PointeeDefaultJSON) {
  AddressSpaceInfo generic{"generic", 1, true, /*is_pointee_default=*/true};
  AddressSpaceInfo local{"local", 3, true};

  json::Value generic_json = toJSON(generic);
  json::Value local_json = toJSON(local);
  EXPECT_EQ(true, generic_json.getAsObject()->getBoolean("is_pointee_default"));
  EXPECT_EQ(nullptr, local_json.getAsObject()->get("is_pointee_default"));

  Expected<AddressSpaceInfo> parsed =
      json::parse<AddressSpaceInfo>(formatv("{0}", generic_json).str());
  ASSERT_THAT_EXPECTED(parsed, Succeeded());
  EXPECT_EQ("generic", parsed->name);
  EXPECT_EQ(1u, parsed->value);
  EXPECT_TRUE(parsed->is_thread_specific);
  EXPECT_TRUE(parsed->is_pointee_default);

  parsed = json::parse<AddressSpaceInfo>(
      R"({"name":"local","value":3,"is_thread_specific":true})");
  ASSERT_THAT_EXPECTED(parsed, Succeeded());
  EXPECT_FALSE(parsed->is_pointee_default);
}
