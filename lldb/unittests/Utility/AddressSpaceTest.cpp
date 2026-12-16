//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/AddressSpace.h"
#include "llvm/Support/JSON.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb_private;

static std::string ToString(const llvm::json::Value &value) {
  return llvm::formatv("{0}", value).str();
}

TEST(AddressSpaceTest, RoundTrip) {
  AddressSpaceInfo info{"local", 2, /*is_thread_specific=*/true};
  llvm::Expected<AddressSpaceInfo> parsed = llvm::json::parse<AddressSpaceInfo>(
      ToString(toJSON(info)), "AddressSpaceInfo");
  ASSERT_THAT_EXPECTED(parsed, llvm::Succeeded());
  EXPECT_EQ(parsed->name, "local");
  EXPECT_EQ(parsed->space_id, 2u);
  EXPECT_TRUE(parsed->is_thread_specific);
}

TEST(AddressSpaceTest, ArrayRoundTrip) {
  std::vector<AddressSpaceInfo> spaces = {
      {"global", 1, false},
      {"local", 2, true},
      {"private", 3, false},
  };
  llvm::json::Array array;
  for (const AddressSpaceInfo &space : spaces)
    array.push_back(toJSON(space));

  llvm::Expected<std::vector<AddressSpaceInfo>> parsed =
      llvm::json::parse<std::vector<AddressSpaceInfo>>(
          ToString(llvm::json::Value(std::move(array))), "AddressSpaceInfo");
  ASSERT_THAT_EXPECTED(parsed, llvm::Succeeded());
  ASSERT_EQ(parsed->size(), 3u);
  EXPECT_EQ((*parsed)[1].name, "local");
  EXPECT_EQ((*parsed)[1].space_id, 2u);
  EXPECT_TRUE((*parsed)[1].is_thread_specific);
  EXPECT_FALSE((*parsed)[0].is_thread_specific);
}

TEST(AddressSpaceTest, MissingFieldFails) {
  // "space_id" is required.
  llvm::Expected<AddressSpaceInfo> parsed = llvm::json::parse<AddressSpaceInfo>(
      R"({"name":"global"})", "AddressSpaceInfo");
  EXPECT_THAT_EXPECTED(parsed, llvm::Failed());
}

TEST(AddressSpaceTest, ApertureRoundTrip) {
  AddressSpaceInfo info{"local", 3,
                        /*is_thread_specific=*/false,
                        FlatAperture{/*base=*/0x100000ULL,
                                     /*size=*/0x4000ULL,
                                     /*pointer_unit=*/4ULL}};
  llvm::Expected<AddressSpaceInfo> parsed = llvm::json::parse<AddressSpaceInfo>(
      ToString(toJSON(info)), "AddressSpaceInfo");
  ASSERT_THAT_EXPECTED(parsed, llvm::Succeeded());
  EXPECT_EQ(parsed->name, "local");
  EXPECT_EQ(parsed->space_id, 3u);
  EXPECT_FALSE(parsed->is_thread_specific);
  ASSERT_TRUE(parsed->flat_aperture.has_value());
  EXPECT_EQ(parsed->flat_aperture->base, 0x100000ULL);
  EXPECT_EQ(parsed->flat_aperture->size, 0x4000ULL);
  EXPECT_EQ(parsed->flat_aperture->pointer_unit, 4ULL);

  // Default AddressSpaceInfo omits optional flat_aperture.
  AddressSpaceInfo plain{"global", 1, /*is_thread_specific=*/false};
  llvm::Expected<AddressSpaceInfo> parsed_plain =
      llvm::json::parse<AddressSpaceInfo>(ToString(toJSON(plain)),
                                          "AddressSpaceInfo");
  ASSERT_THAT_EXPECTED(parsed_plain, llvm::Succeeded());
  EXPECT_EQ(parsed_plain->flat_aperture, std::nullopt);
}

// The pointee flag is sent only when set, and a reply without it reads as
// unset, so servers that don't know the flag still interoperate.
TEST(AddressSpaceTest, PointeeDefaultJSON) {
  AddressSpaceInfo generic{"generic", 1, /*is_thread_specific=*/true};
  generic.is_pointee_default = true;
  AddressSpaceInfo local{"local", 3, /*is_thread_specific=*/true};

  llvm::json::Value generic_json = toJSON(generic);
  llvm::json::Value local_json = toJSON(local);
  EXPECT_EQ(true, generic_json.getAsObject()->getBoolean("is_pointee_default"));
  EXPECT_EQ(nullptr, local_json.getAsObject()->get("is_pointee_default"));

  llvm::Expected<AddressSpaceInfo> parsed =
      llvm::json::parse<AddressSpaceInfo>(ToString(generic_json));
  ASSERT_THAT_EXPECTED(parsed, llvm::Succeeded());
  EXPECT_EQ("generic", parsed->name);
  EXPECT_EQ(1u, parsed->space_id);
  EXPECT_TRUE(parsed->is_thread_specific);
  EXPECT_TRUE(parsed->is_pointee_default);

  parsed = llvm::json::parse<AddressSpaceInfo>(
      R"({"name":"local","space_id":3,"is_thread_specific":true})");
  ASSERT_THAT_EXPECTED(parsed, llvm::Succeeded());
  EXPECT_FALSE(parsed->is_pointee_default);
}

// The watchpoint flag is sent only when set, and a reply without it reads as
// unset, so servers that don't know the flag still interoperate.
TEST(AddressSpaceTest, CanSetWatchpointsJSON) {
  AddressSpaceInfo generic{"generic", 1, /*is_thread_specific=*/true};
  generic.can_set_watchpoints = true;
  AddressSpaceInfo local{"local", 3, /*is_thread_specific=*/true};

  llvm::json::Value generic_json = toJSON(generic);
  llvm::json::Value local_json = toJSON(local);
  EXPECT_EQ(true,
            generic_json.getAsObject()->getBoolean("can_set_watchpoints"));
  EXPECT_EQ(nullptr, local_json.getAsObject()->get("can_set_watchpoints"));

  llvm::Expected<AddressSpaceInfo> parsed =
      llvm::json::parse<AddressSpaceInfo>(ToString(generic_json));
  ASSERT_THAT_EXPECTED(parsed, llvm::Succeeded());
  EXPECT_TRUE(parsed->can_set_watchpoints);

  parsed = llvm::json::parse<AddressSpaceInfo>(
      R"({"name":"local","space_id":3,"is_thread_specific":true})");
  ASSERT_THAT_EXPECTED(parsed, llvm::Succeeded());
  EXPECT_FALSE(parsed->can_set_watchpoints);
}
