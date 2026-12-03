//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Which sections of a cubin get a load address, shared by live debugging and
/// GPU cores so that a cubin's module has the same sections loaded in both.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_UTILITY_NVGPU_CUBINSECTIONS_H
#define LLDB_UTILITY_NVGPU_CUBINSECTIONS_H

#include "llvm/BinaryFormat/ELF.h"
#include <cstdint>

namespace lldb_private::nvgpu {

/// Whether a section of a relocated cubin is loaded, at its own address.
///
/// The driver gives a cubin's code and global data their addresses on the
/// GPU, and leaves its other sections and its segments, such as a kernel's
/// constant bank, at address 0, where those of every cubin would overlap. A
/// section that is not allocated takes no memory, so loading it would only
/// hide the section that holds its address.
///
/// \param[in] flags
///     The section's ELF flags, sh_flags.
///
/// \param[in] address
///     The section's address, sh_addr.
///
/// \return
///     True if the section is allocated and has a nonzero address.
inline bool IsLoadedCubinSection(uint64_t flags, uint64_t address) {
  return (flags & llvm::ELF::SHF_ALLOC) && address != 0;
}

} // namespace lldb_private::nvgpu

#endif // LLDB_UTILITY_NVGPU_CUBINSECTIONS_H
