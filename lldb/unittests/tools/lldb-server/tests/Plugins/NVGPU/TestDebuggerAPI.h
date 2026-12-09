//===-- TestDebuggerAPI.h ---------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_UNITTESTS_NVGPUPLUGIN_TESTDEBUGGERAPI_H
#define LLDB_UNITTESTS_NVGPUPLUGIN_TESTDEBUGGERAPI_H

#include "cudadebugger.h"
#include "llvm/Support/Compiler.h"

extern "C" LLVM_ALWAYS_EXPORT void SetDebuggerAPITestTable(CUDBGAPI api);

/// Set the revision of the API version 13.2 that the library advertises.
extern "C" LLVM_ALWAYS_EXPORT void
SetDebuggerAPITestRevision(uint32_t revision);

#endif
