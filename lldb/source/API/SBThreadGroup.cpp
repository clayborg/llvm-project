//===-- SBThreadGroup.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/API/SBThreadGroup.h"
#include "lldb/API/SBAddress.h"
#include "lldb/API/SBLineEntry.h"
#include "lldb/API/SBStructuredData.h"
#include "lldb/API/SBThread.h"
#include "lldb/Core/StructuredDataImpl.h"
#include "lldb/Target/ThreadGroup.h"
#include "lldb/Utility/ConstString.h"
#include "lldb/Utility/Instrumentation.h"

using namespace lldb;
using namespace lldb_private;

SBThreadGroup::SBThreadGroup() { LLDB_INSTRUMENT_VA(this); }

SBThreadGroup::SBThreadGroup(const SBThreadGroup &rhs)
    : m_opaque_sp(rhs.m_opaque_sp) {
  LLDB_INSTRUMENT_VA(this, rhs);
}

const SBThreadGroup &SBThreadGroup::operator=(const SBThreadGroup &rhs) {
  LLDB_INSTRUMENT_VA(this, rhs);

  if (this != &rhs)
    m_opaque_sp = rhs.m_opaque_sp;
  return *this;
}

SBThreadGroup::SBThreadGroup(const ThreadGroupSP &group_sp)
    : m_opaque_sp(group_sp) {}

SBThreadGroup::~SBThreadGroup() = default;

SBThreadGroup::operator bool() const {
  LLDB_INSTRUMENT_VA(this);

  return m_opaque_sp != nullptr;
}

bool SBThreadGroup::IsValid() const {
  LLDB_INSTRUMENT_VA(this);

  return this->operator bool();
}

uint32_t SBThreadGroup::GetIndex() const {
  LLDB_INSTRUMENT_VA(this);

  return m_opaque_sp ? m_opaque_sp->index : UINT32_MAX;
}

const char *SBThreadGroup::GetName() const {
  LLDB_INSTRUMENT_VA(this);

  if (!m_opaque_sp || m_opaque_sp->name.empty())
    return nullptr;
  return ConstString(m_opaque_sp->name).GetCString();
}

bool SBThreadGroup::HasStopReason() const {
  LLDB_INSTRUMENT_VA(this);

  return m_opaque_sp && m_opaque_sp->stop_reason.has_value();
}

StopReason SBThreadGroup::GetStopReason() const {
  LLDB_INSTRUMENT_VA(this);

  if (!m_opaque_sp)
    return eStopReasonInvalid;
  return m_opaque_sp->stop_reason.value_or(eStopReasonInvalid);
}

lldb::tid_t SBThreadGroup::GetRepresentativeThreadID() const {
  LLDB_INSTRUMENT_VA(this);

  return m_opaque_sp ? m_opaque_sp->representative_tid : LLDB_INVALID_THREAD_ID;
}

SBAddress SBThreadGroup::GetAddress() const {
  LLDB_INSTRUMENT_VA(this);

  if (!m_opaque_sp)
    return SBAddress();
  return SBAddress(m_opaque_sp->address);
}

SBLineEntry SBThreadGroup::GetLineEntry() const {
  LLDB_INSTRUMENT_VA(this);

  if (!m_opaque_sp || !m_opaque_sp->line_entry.IsValid())
    return SBLineEntry();
  return SBLineEntry(&m_opaque_sp->line_entry);
}

size_t SBThreadGroup::GetNumLocations() const {
  LLDB_INSTRUMENT_VA(this);

  return m_opaque_sp ? m_opaque_sp->num_locations : 0;
}

size_t SBThreadGroup::GetNumThreads() const {
  LLDB_INSTRUMENT_VA(this);

  return m_opaque_sp ? m_opaque_sp->threads.size() : 0;
}

SBThread SBThreadGroup::GetThreadAtIndex(size_t idx) const {
  LLDB_INSTRUMENT_VA(this, idx);

  if (!m_opaque_sp || idx >= m_opaque_sp->threads.size())
    return SBThread();
  return SBThread(m_opaque_sp->threads[idx]);
}

uint32_t SBThreadGroup::GetIndexOfThread(lldb::tid_t tid) const {
  LLDB_INSTRUMENT_VA(this, tid);

  if (!m_opaque_sp)
    return UINT32_MAX;
  return m_opaque_sp->GetIndexOfThread(tid).value_or(UINT32_MAX);
}

SBStructuredData SBThreadGroup::GetExtendedInfo() const {
  LLDB_INSTRUMENT_VA(this);

  SBStructuredData data;
  if (m_opaque_sp)
    data.m_impl_up->SetObjectSP(m_opaque_sp->GetExtendedInfo());
  return data;
}

SBStructuredData SBThreadGroup::GetThreadExtendedInfoAtIndex(size_t idx) const {
  LLDB_INSTRUMENT_VA(this, idx);

  SBStructuredData data;
  if (m_opaque_sp)
    data.m_impl_up->SetObjectSP(m_opaque_sp->GetThreadExtendedInfo(idx));
  return data;
}
