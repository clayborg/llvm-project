//===-- TestDebuggerAPI.cpp -----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TestDebuggerAPI.h"

static CUDBGAPI s_api;
static uint32_t s_revision;

extern "C" {
LLVM_ALWAYS_EXPORT uint32_t CUDBG_APICLIENT_PID;
LLVM_ALWAYS_EXPORT uint32_t CUDBG_APICLIENT_REVISION;
LLVM_ALWAYS_EXPORT uint32_t CUDBG_SESSION_ID;
LLVM_ALWAYS_EXPORT char cudbgInjectionPath[4096];

LLVM_ALWAYS_EXPORT void SetDebuggerAPITestTable(CUDBGAPI api) { s_api = api; }

LLVM_ALWAYS_EXPORT void SetDebuggerAPITestRevision(uint32_t revision) {
  s_revision = revision;
}

LLVM_ALWAYS_EXPORT CUDBGResult cudbgGetAPIVersion(uint32_t *major,
                                                  uint32_t *minor,
                                                  uint32_t *revision) {
  // Advertise 13.2 to exercise resumeAllDevices and suspendAllDevices.
  *major = 13;
  *minor = 2;
  *revision = s_revision;
  return CUDBG_SUCCESS;
}

LLVM_ALWAYS_EXPORT CUDBGResult cudbgGetAPI(uint32_t, uint32_t, uint32_t,
                                           CUDBGAPI *api) {
  *api = s_api;
  return CUDBG_SUCCESS;
}
} // extern "C"
