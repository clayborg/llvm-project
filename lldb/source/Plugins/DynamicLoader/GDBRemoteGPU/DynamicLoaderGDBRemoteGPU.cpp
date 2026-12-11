//===-- DynamicLoaderGDBRemoteGPU.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Target/SectionLoadList.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"

#include "DynamicLoaderGDBRemoteGPU.h"
#include "Plugins/Process/gdb-remote/ProcessGDBRemote.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::process_gdb_remote;

LLDB_PLUGIN_DEFINE(DynamicLoaderGDBRemoteGPU)

// Create an instance of this class. This function is filled into the plugin
// info class that gets handed out by the plugin factory and allows the lldb to
// instantiate an instance of this class.
DynamicLoader *DynamicLoaderGDBRemoteGPU::CreateInstance(Process *process,
                                                         bool force) {
  // Only create an instance if the clients ask for this plugin by name. This
  // plugin will be created by the ProcessGDBRemote class by asking for it by
  // name.
  if (force)
    return new DynamicLoaderGDBRemoteGPU(process);
  return nullptr;
}

// Constructor
DynamicLoaderGDBRemoteGPU::DynamicLoaderGDBRemoteGPU(Process *process)
    : DynamicLoader(process) {}

/// Called after attaching a process.
///
/// Allow DynamicLoader plug-ins to execute some code after
/// attaching to a process.
void DynamicLoaderGDBRemoteGPU::DidAttach() { LoadModulesFromGDBServer(true); }

/// Called after attaching a process.
///
/// Allow DynamicLoader plug-ins to execute some code after
/// attaching to a process.
void DynamicLoaderGDBRemoteGPU::DidLaunch() { LoadModulesFromGDBServer(true); }

bool DynamicLoaderGDBRemoteGPU::HandleStopReasonDynamicLoader() {
  return LoadModulesFromGDBServer(false);
}

static ModuleSpec GetModuleSpec(const GPUDynamicLoaderLibraryInfo &info,
                                DataBufferSP data_sp = nullptr) {
  UUID uuid;
  if (info.uuid_str)
    uuid.SetFromStringRef(*info.uuid_str);
  ModuleSpec module_spec(FileSpec(info.pathname), uuid, std::move(data_sp));
  if (info.file_offset)
    module_spec.SetObjectOffset(*info.file_offset);
  if (info.file_size)
    module_spec.SetObjectSize(*info.file_size);
  return module_spec;
}

// A ModuleSpec with no path and no UUID matches every module in a target.
static bool HasPathOrUUID(const ModuleSpec &module_spec) {
  return module_spec.GetFileSpec() || module_spec.GetUUID().IsValid();
}

// Return the load slide (load address minus file address) of the first loaded
// section in \a sections, searching nested sections because a plug-in can load
// a child section without loading its parent segment. Returns std::nullopt if
// no section is loaded.
static std::optional<addr_t> GetLoadOffset(Target &target,
                                           const SectionList &sections) {
  for (const SectionSP &section_sp : sections) {
    const addr_t load_address = section_sp->GetLoadBaseAddress(&target);
    if (load_address != LLDB_INVALID_ADDRESS)
      return load_address - section_sp->GetFileAddress();
    if (std::optional<addr_t> load_offset =
            GetLoadOffset(target, section_sp->GetChildren()))
      return load_offset;
  }
  return std::nullopt;
}

static std::optional<addr_t> GetLoadOffset(Target &target, Module &module) {
  SectionList *sections = module.GetSectionList();
  if (!sections)
    return std::nullopt;
  return GetLoadOffset(target, *sections);
}

// Each loaded copy of a library needs its own Module because a Section can
// have only one load address in a Target. Return the module in \a copies
// loaded at \a load_address (slide), or the first module with no loaded
// sections (for example, after ClearModuleLoadAddress) if none matches.
static ModuleSP FindCopyAt(Target &target, const ModuleList &copies,
                           addr_t load_address) {
  ModuleSP not_loaded_sp;
  for (const ModuleSP &copy_sp : copies.Modules()) {
    std::optional<addr_t> load_offset = GetLoadOffset(target, *copy_sp);
    if (load_offset == load_address)
      return copy_sp;
    if (!load_offset && !not_loaded_sp)
      not_loaded_sp = copy_sp;
  }
  return not_loaded_sp;
}

bool DynamicLoaderGDBRemoteGPU::LoadModulesFromGDBServer(bool full) {
  Log *log = GetLog(LLDBLog::DynamicLoader);

  TargetSP cpu_target_sp = m_process->GetTarget().GetNativeTargetForGPU();
  ProcessSP cpu_process_sp;
  if (cpu_target_sp)
    cpu_process_sp = cpu_target_sp->GetProcessSP();
  
  ProcessGDBRemote *gpu_process = static_cast<ProcessGDBRemote *>(m_process);
  /// The GDB remote connection that we will to send the shared library request
  /// to.
  ProcessGDBRemote *send_process = gpu_process;
  GPUDynamicLoaderArgs args;
  args.full = full;

  // Read the LLDB settings to see where the GPU plug-in wants the request sent
  // to. This will either go to the GPU GDB connection and ask the 
  // NativeProcessProtocol, or to the CPU GDB connection which will then ask the
  // LLDBServerPlugin.
  std::optional<LLDBSettings> process_settings =
      gpu_process->GetGDBRemote().GetLLDBSettings();
  if (process_settings && !process_settings->send_dyld_packet_to_gpu) {
    // We need to send the GPU dyld packet through the CPU GDB remote
    // connection.
    send_process = static_cast<ProcessGDBRemote *>(cpu_process_sp.get());
    // Fill in the GPU plug-in name so the CPU GDB connection can send the
    // shared library request to the right GPU plug-in.
    args.plugin_name = process_settings->gpu_plugin_name;
  }

  if (send_process == nullptr)
    return false;
  std::optional<GPUDynamicLoaderResponse> response =
      send_process->GetGDBRemote().GetGPUDynamicLoaderLibraryInfos(args);
  if (!response) {
    LLDB_LOG(log, "Failed to get dynamic loading info from GDB server");
    return false;
  }

  // Process consecutive load and unload runs in order so unloads clear
  // sections and breakpoint sites before a subsequent load reuses the same
  // addresses.
  llvm::ArrayRef<GPUDynamicLoaderLibraryInfo> infos = response->library_infos;
  while (!infos.empty()) {
    const bool load = infos.front().load;
    llvm::ArrayRef<GPUDynamicLoaderLibraryInfo> run =
        infos.take_while([load](const GPUDynamicLoaderLibraryInfo &info) {
          return info.load == load;
        });
    infos = infos.drop_front(run.size());
    if (load)
      LoadLibraries(run);
    else
      UnloadLibraries(run);
  }
  return true; // Handled the request.
}

void DynamicLoaderGDBRemoteGPU::LoadLibraries(
    llvm::ArrayRef<GPUDynamicLoaderLibraryInfo> infos) {
  Log *log = GetLog(LLDBLog::DynamicLoader);
  Target &target = m_process->GetTarget();

  ModuleList loaded_module_list;
  for (const GPUDynamicLoaderLibraryInfo &info : infos) {
    ModuleSpec module_spec = GetModuleSpec(info);
    if (!HasPathOrUUID(module_spec)) {
      LLDB_LOG(log, "Ignoring a library to load with no path and no UUID");
      continue;
    }
    // Reuse a matching module already in the target (for example, on a full
    // report, an incremental section load, or after clearing load addresses)
    // instead of reading the image again or creating a duplicate module.
    ModuleList matching_module_list;
    target.GetImages().FindModules(module_spec, matching_module_list);
    ModuleSP module_sp =
        info.load_address
            ? FindCopyAt(target, matching_module_list, *info.load_address)
            : matching_module_list.GetModuleAtIndex(0);

    // Add with notify=false so ModulesDidLoad runs once below after section
    // load addresses are set.
    bool added_to_target = false;
    if (!module_sp) {
      // Skip a library whose image cannot be read. The file at its pathname
      // need not hold the same image.
      llvm::Expected<DataBufferSP> image = ReadMemoryImage(info);
      if (!image) {
        LLDB_LOG_ERROR(log, image.takeError(), "Skipping \"{1}\": {0}",
                       info.pathname);
        continue;
      }
      if (*image) {
        // Each load of an in-memory image gets a new module, even when an
        // unloaded module was made from the same bytes. Keep in-memory images
        // out of the shared module cache, which would match a later image to
        // this module by name alone. Like Process::ReadModuleFromMemory, this
        // path also skips the platform's locate-module callback.
        module_sp =
            std::make_shared<Module>(GetModuleSpec(info, std::move(*image)));
        if (!module_sp->GetObjectFile()) {
          LLDB_LOG(log, "No object file in the memory image of \"{0}\"",
                   info.pathname);
          continue;
        }
        m_never_reloaded_modules.try_emplace(module_sp.get(), module_sp);
        target.GetImages().Append(module_sp, /*notify=*/false);
      } else if (ModuleSP unloaded_sp =
                     TakeUnloadedModule(module_spec, info.load_address)) {
        module_sp = std::move(unloaded_sp);
        target.GetImages().Append(module_sp, /*notify=*/false);
      } else if (ModuleSP other_copy_sp =
                     matching_module_list.GetModuleAtIndex(0)) {
        // Target::GetOrCreateModule can return the module of a loaded copy,
        // from the target or from the shared module cache, which keeps one
        // module per file. So this copy gets a module outside the cache.
        ModuleSpec copy_spec(module_spec);
        copy_spec.GetFileSpec() = other_copy_sp->GetFileSpec();
        copy_spec.GetPlatformFileSpec() = other_copy_sp->GetPlatformFileSpec();
        copy_spec.GetArchitecture() = other_copy_sp->GetArchitecture();
        copy_spec.GetSymbolFileSpec() = other_copy_sp->GetSymbolFileFileSpec();
        module_sp = std::make_shared<Module>(copy_spec);
        if (!module_sp->GetObjectFile()) {
          LLDB_LOG(log, "No object file for another copy of \"{0}\"",
                   info.pathname);
          continue;
        }
        target.GetImages().Append(module_sp, /*notify=*/false);
      } else {
        Status error;
        module_sp =
            target.GetOrCreateModule(module_spec, /*notify=*/false, &error);
        if (!module_sp) {
          LLDB_LOG(log, "Failed to get or create a module for \"{0}\": {1}",
                   info.pathname, error);
          continue;
        }
      }
      added_to_target = true;
    }

    LLDB_LOG(log, "{0} module for \"{1}\": {2:x}",
             added_to_target ? "Added" : "Reusing", info.pathname,
             module_sp.get());
    bool changed = false;
    if (info.load_address) {
      LLDB_LOG(log, "Setting load address for module \"{0}\" to {1:x}",
               info.pathname, *info.load_address);

      module_sp->SetLoadAddress(target, *info.load_address,
                                /*value_is_offset=*/true, changed);
    } else if (!info.loaded_sections.empty()) {
      SectionList *section_list = module_sp->GetSectionList();
      for (const GPUSectionInfo &sect : info.loaded_sections) {
        if (!section_list || sect.names.empty())
          continue;
        // Find the section by name using the names specified. If there is
        // only one name, then find it. If there are multiple names, the
        // topmost section name comes first, and we find child sections by
        // name within the previous section.
        SectionSP section_sp;
        for (const std::string &section_name : sect.names) {
          ConstString name(section_name);
          if (section_sp)
            section_sp = section_sp->GetChildren().FindSectionByName(name);
          else
            section_sp = section_list->FindSectionByName(name);
          if (!section_sp)
            break;
        }
        if (section_sp) {
          LLDB_LOG(log, "Loading module \"{0}\" section \"{1}\" to {2:x}",
                   info.pathname, section_sp->GetName(), sect.load_address);
          if (target.SetSectionLoadAddress(section_sp, sect.load_address,
                                           /*warn_multiple=*/true))
            changed = true;
        } else {
          LLDB_LOG(log, "Failed to find section \"{0}\" in module \"{1}\"",
                   llvm::join(sect.names, "/"), info.pathname);
        }
      }
    } else {
      // Neither info.load_address nor info.loaded_sections were set. Load
      // this binary at the file addresses with no offset.
      module_sp->SetLoadAddress(target, 0, /*value_is_offset=*/true, changed);
    }
    if (changed || added_to_target) {
      LLDB_LOG(log, "Module \"{0}\" was loaded, notifying target",
               info.pathname);
      loaded_module_list.AppendIfNeeded(module_sp);
    }
  }
  target.ModulesDidLoad(loaded_module_list);
}

llvm::Expected<DataBufferSP> DynamicLoaderGDBRemoteGPU::ReadMemoryImage(
    const GPUDynamicLoaderLibraryInfo &info) const {
  if (!info.native_memory_address || !info.native_memory_size)
    return nullptr;
  Log *log = GetLog(LLDBLog::DynamicLoader);
  const addr_t address = *info.native_memory_address;
  const addr_t size = *info.native_memory_size;
  LLDB_LOG(log, "Reading \"{0}\" from memory at {1:x}", info.pathname, address);
  TargetSP cpu_target_sp = m_process->GetTarget().GetNativeTargetForGPU();
  if (!cpu_target_sp)
    return llvm::createStringError("no CPU target to read the image from");
  ProcessSP cpu_process_sp = cpu_target_sp->GetProcessSP();
  if (!cpu_process_sp)
    return llvm::createStringError("no CPU process to read the image from");
  auto data_sp = std::make_shared<DataBufferHeap>(size, 0);
  Status error;
  const size_t bytes_read = cpu_process_sp->ReadMemory(
      address, data_sp->GetBytes(), data_sp->GetByteSize(), error);
  if (bytes_read == size)
    return data_sp;
  if (error.Fail())
    return llvm::createStringError(
        llvm::formatv("cannot read the image at {0:x}: {1}", address, error));
  // A read from the memory cache can come up short with no error.
  return llvm::createStringError(
      llvm::formatv("read only {0} of the {1} bytes of the image at {2:x}",
                    bytes_read, size, address));
}

void DynamicLoaderGDBRemoteGPU::UnloadLibraries(
    llvm::ArrayRef<GPUDynamicLoaderLibraryInfo> infos) {
  Log *log = GetLog(LLDBLog::DynamicLoader);
  Target &target = m_process->GetTarget();

  ModuleList reloadable_module_list;
  ModuleList discarded_module_list;
  for (const GPUDynamicLoaderLibraryInfo &info : infos) {
    ModuleSpec module_spec = GetModuleSpec(info);
    if (!HasPathOrUUID(module_spec)) {
      LLDB_LOG(log, "Ignoring a library to unload with no path and no UUID");
      continue;
    }
    LLDB_LOG(log, "Unloading module \"{0}\"", info.pathname);
    ModuleList matching_module_list;
    target.GetImages().FindModules(module_spec, matching_module_list);
    // An entry with a load address unloads one copy and leaves the other
    // copies of the library loaded.
    if (info.load_address) {
      ModuleSP copy_sp =
          FindCopyAt(target, matching_module_list, *info.load_address);
      matching_module_list.Clear();
      if (copy_sp)
        matching_module_list.Append(copy_sp);
    }
    bool removed = false;
    for (const ModuleSP &module_sp : matching_module_list.Modules()) {
      // Remove before notifying so eBroadcastBitModulesUnloaded listeners see
      // the updated image list.
      if (!target.GetImages().Remove(module_sp, /*notify=*/false))
        continue;
      removed = true;
      // A module in m_never_reloaded_modules, or one whose file changed on
      // disk, will never be reloaded, so delete its breakpoint locations.
      // Breakpoints will resolve again in the next loaded module.
      if (m_never_reloaded_modules.contains(module_sp.get()) ||
          module_sp->FileHasChanged()) {
        m_never_reloaded_modules.try_emplace(module_sp.get(), module_sp);
        discarded_module_list.Append(module_sp);
        continue;
      }
      // A later load can reuse this file-backed module, so keep its unresolved
      // breakpoint locations and options. Record the load offset before
      // ModulesDidUnload below clears the sections.
      m_unloaded_file_modules.push_back(
          {module_sp, GetLoadOffset(target, *module_sp)});
      reloadable_module_list.Append(module_sp);
    }
    if (!removed)
      LLDB_LOG(log, "No module to unload for \"{0}\"", info.pathname);
  }
  target.ModulesDidUnload(reloadable_module_list, /*delete_locations=*/false);
  target.ModulesDidUnload(discarded_module_list, /*delete_locations=*/true);
}

ModuleSP DynamicLoaderGDBRemoteGPU::TakeUnloadedModule(
    const ModuleSpec &module_spec, std::optional<addr_t> load_address) {
  RetireChangedFileModules(module_spec);
  auto matches = [&](const UnloadedModule &unloaded) {
    return unloaded.module_sp->MatchesModuleSpec(module_spec);
  };
  auto it = m_unloaded_file_modules.end();
  if (load_address)
    it = llvm::find_if(
        m_unloaded_file_modules, [&](const UnloadedModule &unloaded) {
          return unloaded.load_offset == load_address && matches(unloaded);
        });
  if (it == m_unloaded_file_modules.end())
    it = llvm::find_if(m_unloaded_file_modules, matches);
  if (it == m_unloaded_file_modules.end())
    return nullptr;
  ModuleSP module_sp = std::move(it->module_sp);
  m_unloaded_file_modules.erase(it);
  return module_sp;
}

void DynamicLoaderGDBRemoteGPU::RetireChangedFileModules(
    const ModuleSpec &module_spec) {
  const FileSpec &file = module_spec.GetFileSpec();
  ModuleList changed_module_list;
  llvm::erase_if(m_unloaded_file_modules, [&](const UnloadedModule &unloaded) {
    Module &module = *unloaded.module_sp;
    const bool matches_path =
        file && (FileSpec::Match(file, module.GetFileSpec()) ||
                 FileSpec::Match(file, module.GetPlatformFileSpec()));
    if ((!matches_path && !module.MatchesModuleSpec(module_spec)) ||
        !module.FileHasChanged())
      return false;
    changed_module_list.Append(unloaded.module_sp);
    return true;
  });
  if (changed_module_list.IsEmpty())
    return;
  for (const ModuleSP &module_sp : changed_module_list.Modules())
    m_never_reloaded_modules.try_emplace(module_sp.get(), module_sp);
  // These modules were already reported as unloaded, so only delete their
  // breakpoint locations.
  Target &target = m_process->GetTarget();
  target.GetBreakpointList().UpdateBreakpoints(
      changed_module_list, /*load=*/false, /*delete_locations=*/true);
  target.GetBreakpointList(/*internal=*/true)
      .UpdateBreakpoints(changed_module_list, /*load=*/false,
                         /*delete_locations=*/true);
}

ThreadPlanSP
DynamicLoaderGDBRemoteGPU::GetStepThroughTrampolinePlan(Thread &thread,
                                                        bool stop_others) {
  return ThreadPlanSP();
}

Status DynamicLoaderGDBRemoteGPU::CanLoadImage() {
  return Status::FromErrorString("can't load images on GPU targets");
}

void DynamicLoaderGDBRemoteGPU::Initialize() {
  PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                GetPluginDescriptionStatic(), CreateInstance);
}

void DynamicLoaderGDBRemoteGPU::Terminate() {
  PluginManager::UnregisterPlugin(CreateInstance);
}

llvm::StringRef DynamicLoaderGDBRemoteGPU::GetPluginDescriptionStatic() {
  return "Dynamic loader plug-in for GPU targets that uses GDB remote packets "
         "tailored for GPUs to get the library load and unload information from"
         " the lldb-server GPU plug-in GDB server connection.";
}
