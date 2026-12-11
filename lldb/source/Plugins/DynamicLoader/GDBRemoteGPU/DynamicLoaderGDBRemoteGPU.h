//===-- DynamicLoaderGDBRemoteGPU.h -----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_DYNAMICLOADER_STATIC_DYNAMICLOADERGDBREMOTEGPU_H
#define LLDB_SOURCE_PLUGINS_DYNAMICLOADER_STATIC_DYNAMICLOADERGDBREMOTEGPU_H

#include "lldb/Target/DynamicLoader.h"
#include "lldb/Target/Process.h"
#include "lldb/Utility/FileSpec.h"
#include "lldb/Utility/GPUGDBRemotePackets.h"
#include "lldb/Utility/UUID.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"

#include <optional>
#include <vector>

/// A dynamic loader class for lldb-server GPU plug-ins.
///
/// GPUs have special requirements for loading and unloading shared libraries
/// and this class implements the DynamicLoader interface to support these
/// targets. The lldb-server GPU plug-ins implement functions that return the
/// information needed to load and unload shared libraries by handling the
/// "jGPUPluginGetDynamicLoaderLibraryInfo" packet. Many GPUs have drivers that
/// coordinate the loading and unloading of shared libraries, but they don't use
/// the standard method of setting a breakpoint in the target and handle the
/// breakpoint callback in the dynamic loader plug-in. Instead, the drivers 
/// have callbacks or notifications that tell the lldb-server GPU plug-in when
/// a shared library is loaded or unloaded. 
class DynamicLoaderGDBRemoteGPU : public lldb_private::DynamicLoader {
public:
  DynamicLoaderGDBRemoteGPU(lldb_private::Process *process);

  // Static Functions
  static void Initialize();

  static void Terminate();

  static llvm::StringRef GetPluginNameStatic() { return "gdb-remote-gpu"; }

  static llvm::StringRef GetPluginDescriptionStatic();

  static lldb_private::DynamicLoader *
  CreateInstance(lldb_private::Process *process, bool force);

  /// Called after attaching a process.
  ///
  /// Allow DynamicLoader plug-ins to execute some code after
  /// attaching to a process.
  void DidAttach() override;

  void DidLaunch() override;

  bool HandleStopReasonDynamicLoader() override;
  
  lldb::ThreadPlanSP GetStepThroughTrampolinePlan(lldb_private::Thread &thread,
                                                  bool stop_others) override;

  lldb_private::Status CanLoadImage() override;

  // PluginInterface protocol
  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }

private:
  /// Load all modules by sending a "jGPUPluginGetDynamicLoaderLibraryInfo"
  /// packet to the GDB server.
  ///
  /// \param[in] full
  ///     If true, load all modules. If false, load or unload only new modules.
  ///
  /// \returns True if the GDB server supports the packet named 
  ///     "jGPUPluginGetDynamicLoaderLibraryInfo", false otherwise.
  bool LoadModulesFromGDBServer(bool full);

  void LoadLibraries(
      llvm::ArrayRef<lldb_private::GPUDynamicLoaderLibraryInfo> infos);

  void UnloadLibraries(
      llvm::ArrayRef<lldb_private::GPUDynamicLoaderLibraryInfo> infos);

  /// Read a library's image from the CPU process's memory.
  ///
  /// \return
  ///     The image, an empty pointer if \a info does not give both a memory
  ///     address and size, or an error if the image cannot be read.
  llvm::Expected<lldb::DataBufferSP>
  ReadMemoryImage(const lldb_private::GPUDynamicLoaderLibraryInfo &info) const;

  /// Reclaim a previously unloaded file-backed module from
  /// m_unloaded_file_modules so its breakpoint locations are preserved.
  /// Retires changed modules matching \a module_spec first.
  ///
  /// \param[in] module_spec
  ///     The library to load.
  ///
  /// \param[in] load_address
  ///     If set, prefer a module previously unloaded from this load slide.
  ///
  /// \return
  ///     A matching unchanged module, or nullptr if none is available.
  lldb::ModuleSP TakeUnloadedModule(const lldb_private::ModuleSpec &module_spec,
                                    std::optional<lldb::addr_t> load_address);

  /// Move unloaded modules matching \a module_spec whose file changed on disk
  /// to m_never_reloaded_modules and delete their breakpoint locations, since
  /// they will never be reloaded.
  ///
  /// \param[in] module_spec
  ///     Matched by path as well as full spec so a replaced file with a new
  ///     UUID and a module at another path matched by UUID are both retired.
  void RetireChangedFileModules(const lldb_private::ModuleSpec &module_spec);

  // Values, types, and expression results can point into a Module without
  // owning it, so unloaded modules stay alive here until the process is
  // finalized.

  /// Modules that no load takes back once they are unloaded. Memory-backed
  /// modules are added when this loader creates them, because a new image may
  /// share an old pathname. File-backed modules whose file changed on disk are
  /// added on unload or when a later load checks unloaded modules.
  /// UnloadLibraries or RetireChangedFileModules deletes their breakpoint
  /// locations.
  llvm::DenseMap<const lldb_private::Module *, lldb::ModuleSP>
      m_never_reloaded_modules;

  struct UnloadedModule {
    lldb::ModuleSP module_sp;
    /// Load slide of the module's sections when it was unloaded.
    std::optional<lldb::addr_t> load_offset;
  };

  /// Unloaded file-backed modules available for reuse on a later load, keeping
  /// them alive across orphan-module sweeps and avoiding duplicate modules on
  /// reload.
  std::vector<UnloadedModule> m_unloaded_file_modules;
};

#endif // LLDB_SOURCE_PLUGINS_DYNAMICLOADER_STATIC_DYNAMICLOADERGDBREMOTEGPU_H
