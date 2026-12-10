//===-- AddressSpace.cpp ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/AddressSpace.h"

using namespace llvm;
using namespace llvm::json;

namespace lldb_private {

//------------------------------------------------------------------------------
// AddressSpaceInfo
//------------------------------------------------------------------------------

bool fromJSON(const json::Value &value, AddressSpaceInfo &data, Path path) {
  ObjectMapper o(value, path);
  return o && 
      o.map("name", data.name) && 
      o.map("value", data.value) && 
      o.map("is_thread_specific", data.is_thread_specific) &&
      o.mapOptional("is_pointee_default", data.is_pointee_default);
}

json::Value toJSON(const AddressSpaceInfo &data) {
  Object object{{"name", data.name},
                {"value", data.value},
                {"is_thread_specific", data.is_thread_specific}};
  // Only sent when set, so other servers' replies stay the same.
  if (data.is_pointee_default)
    object.try_emplace("is_pointee_default", true);
  return json::Value(std::move(object));
}


} // namespace lldb_private
