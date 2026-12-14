//===-- ObjectContainerLLVMOffloadBinary.h ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_OBJECTCONTAINER_LLVM_OFFLOAD_BINARY_OBJECTCONTAINERLLVMOFFLOADBINARY_H
#define LLDB_SOURCE_PLUGINS_OBJECTCONTAINER_LLVM_OFFLOAD_BINARY_OBJECTCONTAINERLLVMOFFLOADBINARY_H

#include "lldb/Symbol/ObjectContainer.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/FileSpec.h"
#include <vector>

/// Lists the device images in the .llvm.offloading sections of an ELF file.
/// Clang puts the GPU code of an OpenMP program there, each image wrapped in an
/// LLVM offload binary (see llvm/Object/OffloadBinary.h).
class ObjectContainerLLVMOffloadBinary : public lldb_private::ObjectContainer {
public:
  ObjectContainerLLVMOffloadBinary(const lldb::ModuleSP &module_sp,
                                   lldb::DataBufferSP &data_sp,
                                   lldb::offset_t data_offset,
                                   const lldb_private::FileSpec *file,
                                   lldb::offset_t offset,
                                   lldb::offset_t length);

  ~ObjectContainerLLVMOffloadBinary() override;

  static void Initialize();
  static void Terminate();

  static llvm::StringRef GetPluginNameStatic() { return "llvm-offload-binary"; }

  static llvm::StringRef GetPluginDescriptionStatic() {
    return "LLVM offload binary object container reader.";
  }

  static lldb_private::ObjectContainer *
  CreateInstance(const lldb::ModuleSP &module_sp, lldb::DataBufferSP &data_sp,
                 lldb::offset_t data_offset, const lldb_private::FileSpec *file,
                 lldb::offset_t file_offset, lldb::offset_t length);

  static size_t GetModuleSpecifications(const lldb_private::FileSpec &file,
                                        lldb::DataBufferSP &data_sp,
                                        lldb::offset_t data_offset,
                                        lldb::offset_t file_offset,
                                        lldb::offset_t file_size,
                                        lldb_private::ModuleSpecList &specs);

  bool ParseHeader() override;

  size_t GetNumArchitectures() const override;

  bool GetArchitectureAtIndex(uint32_t idx,
                              lldb_private::ArchSpec &arch) const override;

  lldb::ObjectFileSP GetObjectFile(const lldb_private::FileSpec *file) override;

  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }

protected:
  struct Entry {
    lldb_private::ArchSpec arch;
    uint64_t offset = 0; // Where the image starts in the file.
    uint64_t size = 0;
  };
  std::vector<Entry> m_entries;

  static bool FindEntries(const lldb_private::FileSpec &file,
                          std::vector<Entry> &entries);
};

#endif // LLDB_SOURCE_PLUGINS_OBJECTCONTAINER_LLVM_OFFLOAD_BINARY_OBJECTCONTAINERLLVMOFFLOADBINARY_H
