//===-- ELFLinkMap.h --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_UTILITY_ELFLINKMAP_H
#define LLDB_SOURCE_PLUGINS_PROCESS_UTILITY_ELFLINKMAP_H

namespace lldb_private {

/// The public fields of the SVR4 link_map, with target-sized addresses.
template <typename T> struct ELFLinkMap {
  T l_addr;
  T l_name;
  T l_ld;
  T l_next;
  T l_prev;
};

} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_PROCESS_UTILITY_ELFLINKMAP_H
