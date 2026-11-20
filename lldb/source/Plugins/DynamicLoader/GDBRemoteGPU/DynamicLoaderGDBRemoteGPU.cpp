//===-- DynamicLoaderGDBRemoteGPU.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Target/SectionLoadList.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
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

// An empty ModuleSpec (no path and no UUID) matches every module in a target.
static bool NamesLibrary(const ModuleSpec &module_spec) {
  return module_spec.GetFileSpec() || module_spec.GetUUID().IsValid();
}

// Target::ModulesDidUnload only unloads top-level sections, whereas
// GPUSectionInfo::names can load nested child sections directly.
static void UnloadNestedSections(Target &target, const Section &section) {
  for (const SectionSP &child_sp : section.GetChildren()) {
    target.SetSectionUnloaded(child_sp);
    UnloadNestedSections(target, *child_sp);
  }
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
  TargetSP cpu_target_sp = target.GetNativeTargetForGPU();
  ProcessSP cpu_process_sp;
  if (cpu_target_sp)
    cpu_process_sp = cpu_target_sp->GetProcessSP();

  ModuleList loaded_module_list;
  for (const GPUDynamicLoaderLibraryInfo &info : infos) {
    ModuleSpec module_spec = GetModuleSpec(info);
    if (!NamesLibrary(module_spec)) {
      LLDB_LOG(log, "Ignoring a library to load with no path and no UUID");
      continue;
    }
    // Reuse an existing module if the plug-in is loading additional sections
    // for it, avoiding an unnecessary memory read below.
    ModuleSP module_sp = target.GetImages().FindFirstModule(module_spec);

    std::shared_ptr<DataBufferHeap> data_sp;
    if (!module_sp && info.native_memory_address && info.native_memory_size) {
      LLDB_LOG(log, "Reading \"{0}\" from memory at {1:x}", info.pathname,
               *info.native_memory_address);
      if (cpu_target_sp) {
        if (cpu_process_sp) {
          data_sp =
              std::make_shared<DataBufferHeap>(*info.native_memory_size, 0);
          Status error;
          const size_t bytes_read = cpu_process_sp->ReadMemory(
              *info.native_memory_address, data_sp->GetBytes(),
              data_sp->GetByteSize(), error);
          if (bytes_read != *info.native_memory_size) {
            LLDB_LOG(log, "Failed to read \"{0}\" from memory at {1:x}: {2}",
                     info.pathname, *info.native_memory_address, error);
            data_sp.reset();
          }
        } else {
          LLDB_LOG(log, "Invalid CPU process for \"{0}\" from memory at {1:x}",
                   info.pathname, *info.native_memory_address);
        }
      } else {
        LLDB_LOG(log, "Invalid CPU target for \"{0}\" from memory at {1:x}",
                 info.pathname, *info.native_memory_address);
      }
    }

    // Add with notify=false so ModulesDidLoad runs once below after section
    // load addresses are set.
    bool added_to_target = false;
    if (!module_sp) {
      if (data_sp) {
        // Keep in-memory images out of the shared module cache so unloaded
        // modules can be freed and reloads don't reuse stale data.
        module_sp = std::make_shared<Module>(GetModuleSpec(info, data_sp));
        if (module_sp->GetObjectFile()) {
          target.GetImages().Append(module_sp, /*notify=*/false);
          added_to_target = true;
        } else {
          module_sp.reset();
        }
      } else {
        module_sp = target.GetOrCreateModule(module_spec, /*notify=*/false);
        added_to_target = static_cast<bool>(module_sp);
      }
    }
    if (module_sp) {
      LLDB_LOG(log, "Created module for \"{0}\": {1:x}", info.pathname,
               module_sp.get());
      bool changed = false;
      if (info.load_address) {
        LLDB_LOG(log, "Setting load address for module \"{0}\" to {1:x}",
                 info.pathname, *info.load_address);

        module_sp->SetLoadAddress(target, *info.load_address,
                                  /*value_is_offset=*/true, changed);
      } else if (!info.loaded_sections.empty()) {

        // Set the load address of the module to the first loaded section.
        bool warn_multiple = true;
        for (const GPUSectionInfo &sect : info.loaded_sections) {
          if (sect.names.empty())
            continue;
          // Find the section by name using the names specified. If there is
          // only on name, them find it. If there are multiple names, the top
          // most section names comes first and then we find child sections
          // by name within the previous section.
          SectionSP section_sp;
          for (uint32_t i = 0; i < sect.names.size(); ++i) {
            ConstString name(sect.names[i]);
            if (section_sp)
              section_sp = section_sp->GetChildren().FindSectionByName(name);
            else
              section_sp = module_sp->GetSectionList()->FindSectionByName(name);
            if (!section_sp)
              break;
          }
          if (section_sp) {
            LLDB_LOG(log, "Loading module \"{0}\" section \"{1}\" to {2:x}",
                     info.pathname, section_sp->GetName(), sect.load_address);
            if (target.SetSectionLoadAddress(section_sp, sect.load_address,
                                             warn_multiple))
              changed = true;
          } else {
            LLDB_LOG(log, "Failed to find section \"{0}\" in module \"{1}\"",
                     llvm::join(sect.names, "/"), info.pathname);
          }
        }
      } else {
        // Neither info.load_address nor info.loaded_sections were set. Load
        // this binary at the file addresses with no offset.
        module_sp->SetLoadAddress(target, 0, true /*value_is_offset*/, changed);
      }
      if (changed || added_to_target) {
        LLDB_LOG(log, "Module \"{0}\" was loaded, notifying target",
                 info.pathname);
        loaded_module_list.AppendIfNeeded(module_sp);
      }
    }
  }
  target.ModulesDidLoad(loaded_module_list);
}

void DynamicLoaderGDBRemoteGPU::UnloadLibraries(
    llvm::ArrayRef<GPUDynamicLoaderLibraryInfo> infos) {
  Log *log = GetLog(LLDBLog::DynamicLoader);
  Target &target = m_process->GetTarget();

  ModuleList reloadable_module_list;
  ModuleList discarded_module_list;
  for (const GPUDynamicLoaderLibraryInfo &info : infos) {
    ModuleSpec module_spec = GetModuleSpec(info);
    if (!NamesLibrary(module_spec)) {
      LLDB_LOG(log, "Ignoring a library to unload with no path and no UUID");
      continue;
    }
    LLDB_LOG(log, "Unloading module \"{0}\"", info.pathname);
    ModuleList matching_module_list;
    target.GetImages().FindModules(module_spec, matching_module_list);
    if (matching_module_list.IsEmpty())
      LLDB_LOG(log, "No module to unload for \"{0}\"", info.pathname);

    for (const ModuleSP &module_sp : matching_module_list.Modules()) {
      // Remove before notifying so eBroadcastBitModulesUnloaded listeners see
      // the updated image list.
      target.GetImages().Remove(module_sp, /*notify=*/false);
      if (const SectionList *sections = module_sp->GetSectionList())
        for (const SectionSP &section_sp : *sections)
          UnloadNestedSections(target, *section_sp);
      // Keep unresolved breakpoint locations for cached (file-backed) modules
      // so location state survives reload; delete them for uncached in-memory
      // modules since a reload always creates a new Module.
      if (ModuleList::ModuleIsInCache(module_sp.get()))
        reloadable_module_list.Append(module_sp);
      else
        discarded_module_list.Append(module_sp);
    }
  }
  target.ModulesDidUnload(reloadable_module_list, /*delete_locations=*/false);
  target.ModulesDidUnload(discarded_module_list, /*delete_locations=*/true);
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
