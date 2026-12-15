//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/ProcessAddress.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

using namespace lldb_private;

llvm::raw_ostream &lldb_private::operator<<(llvm::raw_ostream &os,
                                            const ProcessAddress &address) {
  os << llvm::format_hex(address.GetValue(), 18);
  std::optional<lldb::tid_t> tid = address.GetThreadID();
  if (address.IsInDefaultAddressSpace() && !tid)
    return os;
  os << " (address space " << address.GetAddressSpace();
  if (tid)
    os << ", thread " << llvm::format_hex(*tid, 6);
  return os << ")";
}
