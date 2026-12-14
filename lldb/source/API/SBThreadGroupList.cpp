//===-- SBThreadGroupList.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/API/SBThreadGroupList.h"
#include "lldb/API/SBThreadGroup.h"
#include "lldb/Target/ThreadGroup.h"
#include "lldb/Utility/ConstString.h"
#include "lldb/Utility/Instrumentation.h"

using namespace lldb;
using namespace lldb_private;

SBThreadGroupList::SBThreadGroupList() { LLDB_INSTRUMENT_VA(this); }

SBThreadGroupList::SBThreadGroupList(const SBThreadGroupList &rhs)
    : m_opaque_sp(rhs.m_opaque_sp) {
  LLDB_INSTRUMENT_VA(this, rhs);
}

const SBThreadGroupList &
SBThreadGroupList::operator=(const SBThreadGroupList &rhs) {
  LLDB_INSTRUMENT_VA(this, rhs);

  if (this != &rhs)
    m_opaque_sp = rhs.m_opaque_sp;
  return *this;
}

SBThreadGroupList::SBThreadGroupList(const ThreadGroupListSP &list_sp)
    : m_opaque_sp(list_sp) {}

SBThreadGroupList::~SBThreadGroupList() = default;

SBThreadGroupList::operator bool() const {
  LLDB_INSTRUMENT_VA(this);

  return m_opaque_sp != nullptr;
}

bool SBThreadGroupList::IsValid() const {
  LLDB_INSTRUMENT_VA(this);

  return this->operator bool();
}

const char *SBThreadGroupList::GetGroupBy() const {
  LLDB_INSTRUMENT_VA(this);

  if (!m_opaque_sp)
    return nullptr;
  return ConstString(m_opaque_sp->GetGroupBy()).GetCString();
}

uint32_t SBThreadGroupList::GetStopID() const {
  LLDB_INSTRUMENT_VA(this);

  return m_opaque_sp ? m_opaque_sp->GetStopID() : LLDB_INVALID_STOP_ID;
}

size_t SBThreadGroupList::GetSize() const {
  LLDB_INSTRUMENT_VA(this);

  return m_opaque_sp ? m_opaque_sp->GetSize() : 0;
}

SBThreadGroup SBThreadGroupList::GetGroupAtIndex(size_t idx) const {
  LLDB_INSTRUMENT_VA(this, idx);

  if (!m_opaque_sp)
    return SBThreadGroup();
  return SBThreadGroup(m_opaque_sp->GetGroupAtIndex(idx));
}

SBThreadGroup SBThreadGroupList::FindGroupOfThread(lldb::tid_t tid) const {
  LLDB_INSTRUMENT_VA(this, tid);

  if (!m_opaque_sp)
    return SBThreadGroup();
  return SBThreadGroup(m_opaque_sp->FindGroupOfThread(tid));
}
