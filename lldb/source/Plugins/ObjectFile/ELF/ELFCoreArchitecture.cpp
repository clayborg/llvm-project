//===-- ELFCoreArchitecture.cpp -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ELFCoreArchitecture.h"
#include "Plugins/Process/Utility/ELFLinuxCoreNotes.h"
#include "Plugins/Process/Utility/RegisterContextLinux_x86_64.h"
#include "Plugins/Process/Utility/RegisterContext_x86.h"
#include "Plugins/Process/Utility/lldb-x86-register-enums.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/RegisterContext.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "lldb/Utility/RegisterValue.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FormatVariadic.h"
#include <array>
#include <cinttypes>
#include <type_traits>

using namespace lldb;
using namespace lldb_private;
using namespace llvm::ELF;

namespace {
using llvm::support::ulittle32_t;

/// Linux appends user_regs_struct and pr_fpvalid to the status prefix.
struct LinuxPrStatusX86_64 {
  ELFLinuxPrStatus status;
  uint8_t pr_reg[27 * sizeof(uint64_t)];
  ulittle32_t pr_fpvalid;
  ulittle32_t padding;
};
static_assert(sizeof(LinuxPrStatusX86_64) == 336);

} // namespace

// The size of the XSAVE area when only the x87, SSE and AVX state is present.
// The layout of everything up to here is the same for all processors.
static constexpr size_t g_xsave_avx_size =
    offsetof(XSAVE, ymmh) + sizeof(XSAVE::ymmh);
static_assert(g_xsave_avx_size == 832, "size of the XSAVE area is not correct");

// Read by name from the live context, which can have a different layout
// from the Linux core register context (in particular for remote processes).
static bool ReadRegisterBytes(RegisterContext &ctx, llvm::StringRef name,
                              uint8_t *dst, size_t size) {
  const RegisterInfo *reg = ctx.GetRegisterInfoByName(name);
  RegisterValue value;
  if (!reg || !ctx.ReadRegister(reg, value))
    return false;
  Status error;
  return value.GetAsMemoryData(*reg, dst, size, eByteOrderLittle, error) ==
         size;
}

static bool ReadFXSAVE(RegisterContext &ctx, const RegisterInfo *regs,
                       bool full_tag_word, uint8_t *fxsave) {
  using namespace x86_64_with_base;
  const uint32_t base = regs[k_first_fpr].byte_offset;
  bool have_fp = false;
  for (unsigned i = k_first_fpr; i <= k_last_fpr; ++i) {
    const RegisterInfo &reg = regs[i];
    if (reg.value_regs) // Skip aliases such as mm0 (part of st0).
      continue;
    const uint32_t offset = reg.byte_offset - base;
    assert(offset + reg.byte_size <= sizeof(FXSAVE));
    have_fp |= ReadRegisterBytes(ctx, reg.name, fxsave + offset, reg.byte_size);
  }

  // Live Linux contexts expose the full x87 tag word, but FXSAVE stores
  // one bit per register. The core reader already exposes the abridged form.
  if (full_tag_word) {
    uint8_t *tag = fxsave + offsetof(FXSAVE, ftag);
    llvm::support::endian::write16le(
        tag, FullToAbridgedTagWord(llvm::support::endian::read16le(tag)));
  }
  return have_fp;
}

/// Fill in the XSAVE header and the AVX state of an XSAVE area whose FXSAVE
/// area was already filled in.
///
/// \return
///     True if the process has AVX registers.
static bool ReadXSAVE(RegisterContext &reg_ctx, uint8_t *xsave) {
  bool success = false;
  for (size_t i = 0; i < sizeof(XSAVE::ymmh) / sizeof(YMMHReg); ++i) {
    YMMReg ymm;
    if (!ReadRegisterBytes(reg_ctx, llvm::formatv("ymm{0}", i).str(), ymm.bytes,
                           sizeof(ymm.bytes)))
      continue;
    YMMToXState(ymm, xsave + offsetof(FXSAVE, xmm) + i * sizeof(XMMReg),
                xsave + offsetof(XSAVE, ymmh) + i * sizeof(YMMHReg));
    success = true;
  }
  if (!success)
    return false;

  // Advertise just the state we saved in both XCR0 and XSTATE_BV.
  const uint64_t features =
      static_cast<uint64_t>(XSAVE_HDR::XFeature::FP | XSAVE_HDR::XFeature::SSE |
                            XSAVE_HDR::XFeature::YMM);
  llvm::support::endian::write64le(xsave + offsetof(FXSAVE, xcr0), features);
  llvm::support::endian::write64le(xsave + offsetof(XSAVE, header) +
                                       offsetof(XSAVE_HDR, xstate_bv),
                                   features);
  return true;
}

static Status ReadGPRs(RegisterContext &reg_ctx,
                       const RegisterContextLinux_x86_64 &layout,
                       LinuxPrStatusX86_64 &note) {
  // Use the same offsets as RegisterContextLinuxCore_x86. orig_rax is
  // separate from the user-visible register set and may be unavailable.
  using namespace x86_64_with_base;
  assert(sizeof(note.pr_reg) == layout.GetGPRSize());
  const RegisterInfo *regs = layout.GetRegisterInfo();
  for (unsigned i = k_first_gpr; i < k_first_alias; ++i) {
    const RegisterInfo &reg = regs[i];
    if (!ReadRegisterBytes(reg_ctx, reg.name, note.pr_reg + reg.byte_offset,
                           reg.byte_size) &&
        (i == lldb_rip || i == lldb_rsp))
      return Status::FromErrorStringWithFormatv(
          "unable to read {0} for thread {1}", reg.name,
          note.status.pr_pid.value());
  }
  const RegisterInfo &orig = layout.GetOrigAxInfo();
  uint8_t *syscall = note.pr_reg + orig.byte_offset;
  if (!ReadRegisterBytes(reg_ctx, orig.name, syscall, orig.byte_size))
    llvm::support::endian::write64le(syscall, UINT64_MAX);
  return Status();
}

static llvm::Expected<ELFCoreThreadNotes>
ReadX86_64ThreadNotes(Thread &thread, const ProcessInstanceInfo &info,
                      int signo) {
  RegisterContextSP reg_ctx = thread.GetRegisterContext();
  if (!reg_ctx)
    return llvm::createStringError(
        "unable to get the register context of thread %" PRIu64,
        thread.GetID());

  ProcessSP process = thread.GetProcess();
  RegisterContextLinux_x86_64 layout(process->GetTarget().GetArchitecture());
  LinuxPrStatusX86_64 note = {};
  note.status = ELFLinuxPrStatus::Populate(info, thread.GetID(), signo);
  if (Status err = ReadGPRs(*reg_ctx, layout, note); err.Fail())
    return err.takeError();

  std::array<uint8_t, g_xsave_avx_size> xsave = {};
  note.pr_fpvalid = ReadFXSAVE(*reg_ctx, layout.GetRegisterInfo(),
                               process->IsLiveDebugSession(), xsave.data());

  ELFCoreThreadNotes result;
  static_assert(std::is_trivially_copyable_v<LinuxPrStatusX86_64>);
  result.prstatus.assign(reinterpret_cast<const char *>(&note), sizeof(note));
  if (note.pr_fpvalid) {
    const char *bytes = reinterpret_cast<const char *>(xsave.data());
    result.registers.push_back({"CORE", NT_FPREGSET, {bytes, sizeof(FXSAVE)}});
    if (ReadXSAVE(*reg_ctx, xsave.data()))
      result.registers.push_back(
          {"LINUX", NT_X86_XSTATE, {bytes, xsave.size()}});
  }
  return result;
}

const ELFCoreArchitecture *ELFCoreArchitecture::Find(const ArchSpec &arch) {
  static const ELFCoreArchitecture linux_x86_64 = {EM_X86_64, 4096,
                                                   ReadX86_64ThreadNotes};
  if (arch.GetTriple().isOSLinux() &&
      arch.GetMachine() == llvm::Triple::x86_64 &&
      arch.GetAddressByteSize() == 8)
    return &linux_x86_64;
  return nullptr;
}
