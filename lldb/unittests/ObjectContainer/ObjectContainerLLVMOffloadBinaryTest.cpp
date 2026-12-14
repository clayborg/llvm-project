//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/ObjectContainer/LLVM-Offload-Binary/ObjectContainerLLVMOffloadBinary.h"
#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Symbol/ObjectFile.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Object/OffloadBinary.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <string>

using namespace lldb;
using namespace lldb_private;
using llvm::object::ImageKind;
using llvm::object::OffloadBinary;

namespace {

llvm::Expected<TestFile> MakeGPUELF(llvm::StringRef mach) {
  return TestFile::fromYaml(llvm::formatv(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  OSABI:           ELFOSABI_AMDGPU_HSA
  ABIVersion:      0x1
  Type:            ET_DYN
  Machine:         EM_AMDGPU
  Flags:           [ {0} ]
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x2000
    AddressAlign:    0x4
    Content:         '00000000'
...
)",
                                          mach)
                                .str());
}

// Wraps one image in an offload binary, as clang does for each offload arch.
std::string MakeOffloadBinary(ImageKind kind, llvm::StringRef image,
                              llvm::StringRef arch) {
  OffloadBinary::OffloadingImage offloading;
  offloading.TheImageKind = kind;
  offloading.TheOffloadKind = llvm::object::OffloadKind::OFK_OpenMP;
  offloading.StringData["triple"] = "amdgcn-amd-amdhsa";
  offloading.StringData["arch"] = arch;
  offloading.Image = llvm::MemoryBuffer::getMemBuffer(
      image, "", /*RequiresNullTerminator=*/false);
  return OffloadBinary::write(offloading).str().str();
}

llvm::Expected<TestFile> MakeHostELF(llvm::StringRef offloading) {
  std::string yaml = "--- !ELF\n"
                     "FileHeader:\n"
                     "  Class:           ELFCLASS64\n"
                     "  Data:            ELFDATA2LSB\n"
                     "  Type:            ET_DYN\n"
                     "  Machine:         EM_X86_64\n"
                     "Sections:\n"
                     "  - Name:            .llvm.offloading\n"
                     "    Type:            SHT_LLVM_OFFLOADING\n"
                     "    Offset:          0x1000\n"
                     "    AddressAlign:    0x8\n"
                     "    Content:         " +
                     llvm::toHex(offloading) + "\n...\n";
  return TestFile::fromYaml(yaml);
}

std::string GetBytes(TestFile &file) {
  DataBufferSP data = file.moduleSpec().GetData();
  return std::string(reinterpret_cast<const char *>(data->GetBytes()),
                     data->GetByteSize());
}

class ObjectContainerLLVMOffloadBinaryTest : public ::testing::Test {
  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF,
                ObjectContainerLLVMOffloadBinary>
      subsystems;
};

} // namespace

TEST_F(ObjectContainerLLVMOffloadBinaryTest, FindsEachDeviceImage) {
  auto gfx942_file = MakeGPUELF("EF_AMDGPU_MACH_AMDGCN_GFX942");
  ASSERT_THAT_EXPECTED(gfx942_file, llvm::Succeeded());
  auto gfx950_file = MakeGPUELF("EF_AMDGPU_MACH_AMDGCN_GFX950");
  ASSERT_THAT_EXPECTED(gfx950_file, llvm::Succeeded());
  const std::string gfx942 = GetBytes(*gfx942_file);
  const std::string gfx950 = GetBytes(*gfx950_file);

  // Offload binaries sit back to back in the section. The bitcode one is not
  // an object file and should be skipped.
  auto host_file = MakeHostELF(
      MakeOffloadBinary(ImageKind::IMG_Object, gfx942, "gfx942") +
      MakeOffloadBinary(ImageKind::IMG_Bitcode, "BC\xC0\xDE", "gfx90a") +
      MakeOffloadBinary(ImageKind::IMG_Object, gfx950, "gfx950"));
  ASSERT_THAT_EXPECTED(host_file, llvm::Succeeded());
  const std::string host = GetBytes(*host_file);

  llvm::Expected<llvm::sys::fs::TempFile> temp_file =
      host_file->writeToTemporaryFile();
  ASSERT_THAT_EXPECTED(temp_file, llvm::Succeeded());
  const std::string path = temp_file->TmpName;
  llvm::FileRemover file_remover(path);
  ASSERT_THAT_ERROR(temp_file->keep(), llvm::Succeeded());
  FileSpec file(path);

  // The host ELF, then one spec per device image at its place in the file.
  ModuleSpecList specs;
  ASSERT_EQ(3u, ObjectFile::GetModuleSpecifications(file, 0, 0, specs));
  ModuleSpec spec;
  ASSERT_TRUE(specs.GetModuleSpecAtIndex(1, spec));
  EXPECT_EQ(spec.GetObjectOffset(), host.find(gfx942));
  EXPECT_EQ(spec.GetObjectSize(), gfx942.size());
  EXPECT_EQ(spec.GetArchitecture().GetClangTargetCPU(), "gfx942");
  ASSERT_TRUE(specs.GetModuleSpecAtIndex(2, spec));
  EXPECT_EQ(spec.GetObjectOffset(), host.find(gfx950));
  EXPECT_EQ(spec.GetObjectSize(), gfx950.size());
  EXPECT_EQ(spec.GetArchitecture().GetClangTargetCPU(), "gfx950");

  // The GPU runtime names an image by its offset and size in the file, as in
  // file:///path#offset=N&size=M. A module for that slice gets the image.
  ModuleSpec requested(file);
  requested.SetObjectOffset(host.find(gfx950));
  requested.SetObjectSize(gfx950.size());
  auto module_sp = std::make_shared<Module>(requested);
  ASSERT_NE(module_sp->GetObjectFile(), nullptr);
  EXPECT_EQ(module_sp->GetObjectOffset(), requested.GetObjectOffset());
  EXPECT_EQ(module_sp->GetObjectFile()->GetArchitecture().GetClangTargetCPU(),
            "gfx950");
}
