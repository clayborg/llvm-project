//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/ProcessAddress.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(ProcessAddressTest, IsValid) {
  EXPECT_FALSE(ProcessAddress().IsValid());
  EXPECT_FALSE(ProcessAddress(LLDB_INVALID_ADDRESS, 5).IsValid());
  EXPECT_TRUE(ProcessAddress(0).IsValid());
  EXPECT_TRUE(ProcessAddress(0x48, 5, 0x1234).IsValid());
}

TEST(ProcessAddressTest, IsNil) {
  // Only address 0 in the default address space is null.
  EXPECT_TRUE(ProcessAddress(0).IsNil());
  EXPECT_TRUE(ProcessAddress(0, LLDB_DEFAULT_ADDRESS_SPACE_ID, 0x1234).IsNil());
  EXPECT_FALSE(ProcessAddress(0, 5).IsNil());
  EXPECT_FALSE(ProcessAddress(0, 5, 0x1234).IsNil());
  EXPECT_FALSE(ProcessAddress(0x48).IsNil());
  EXPECT_FALSE(ProcessAddress().IsNil());
}

TEST(ProcessAddressTest, CanBeDereferenced) {
  EXPECT_FALSE(ProcessAddress().CanBeDereferenced());
  EXPECT_FALSE(ProcessAddress(0).CanBeDereferenced());
  EXPECT_TRUE(ProcessAddress(0x1000).CanBeDereferenced());
  // Address 0 of another address space is its first byte.
  EXPECT_TRUE(ProcessAddress(0, 5, 0x1234).CanBeDereferenced());
}
