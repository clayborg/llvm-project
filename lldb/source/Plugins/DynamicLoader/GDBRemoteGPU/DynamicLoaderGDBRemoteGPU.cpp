//===-- DynamicLoaderGDBRemoteGPU.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Breakpoint/BreakpointList.h"
#include "lldb/Breakpoint/BreakpointLocation.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Target/SectionLoadList.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"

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
void DynamicLoaderGDBRemoteGPU::DidAttach() {
  if (auto err = LoadModulesFromGDBServer())
    Debugger::ReportError(llvm::toString(std::move(err)));
}

void DynamicLoaderGDBRemoteGPU::DidLaunch() { DidAttach(); }

llvm::Expected<bool>
DynamicLoaderGDBRemoteGPU::HandleStopReasonDynamicLoader() {
  if (auto err = LoadModulesFromGDBServer())
    return std::move(err);
  return true;
}

llvm::Error DynamicLoaderGDBRemoteGPU::LoadModulesFromGDBServer() {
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
  args.full = m_need_full_list;

  // Read the LLDB settings to see where the GPU plug-in wants the request sent
  // to. This will either go to the GPU GDB connection and ask the 
  // NativeProcessProtocol, or to the CPU GDB connection which will then ask the
  // LLDBServerPlugin.
  std::optional<LLDBSettings> process_settings =
      gpu_process->GetGDBRemote().GetLLDBSettings();
  const bool host_loader =
      process_settings && !process_settings->send_dyld_packet_to_gpu;
  if (host_loader) {
    // We need to send the GPU dyld packet through the CPU GDB remote
    // connection.
    send_process = static_cast<ProcessGDBRemote *>(cpu_process_sp.get());
    // Fill in the GPU plug-in name so the CPU GDB connection can send the
    // shared library request to the right GPU plug-in.
    args.plugin_name = process_settings->gpu_plugin_name;
  }

  ModuleList loaded_module_list;
  Target &target = m_process->GetTarget();
  if (!send_process)
    return llvm::createStringError("Missing GPU loader connection");
  std::optional<GPUDynamicLoaderResponse> response =
      send_process->GetGDBRemote().GetGPUDynamicLoaderLibraryInfos(args);
  if (!response)
    return llvm::createStringError("Failed to query GPU modules");
  for (const GPUDynamicLoaderLibraryInfo &info : response->library_infos) {
    std::shared_ptr<DataBufferHeap> data_sp;
    // Read the object file from memory if requested.
    if (info.load && info.native_memory_address && info.native_memory_size) {
      LLDB_LOG(log, "Reading \"{0}\" from memory at {1:x}", info.pathname,
               *info.native_memory_address);
      if (!cpu_process_sp)
        return llvm::createStringError("Missing host process for GPU module");
      data_sp = std::make_shared<DataBufferHeap>(*info.native_memory_size, 0);
      Status error;
      if (cpu_process_sp->ReadMemory(
              *info.native_memory_address, data_sp->GetBytes(),
              data_sp->GetByteSize(), error) != *info.native_memory_size) {
        if (host_loader)
          return llvm::createStringError("Failed to read GPU module %s",
                                         info.pathname.c_str());
        data_sp.reset();
      }
    }
    // Extract the UUID if available.
    UUID uuid;
    if (info.uuid_str)
      uuid.SetFromStringRef(*info.uuid_str);
    // Create a module specification from the info we got.
    ModuleSpec module_spec(FileSpec(info.pathname), uuid, data_sp);
    if (info.file_offset)
      module_spec.SetObjectOffset(*info.file_offset);
    if (info.file_size)
      module_spec.SetObjectSize(*info.file_size);

    // Unload shared libraries
    if (!info.load) {
      ModuleList matching_module_list;
      target.GetImages().FindModules(module_spec, matching_module_list);
      matching_module_list.ForEach([this](const ModuleSP &module_sp) -> IterationAction {
        UnloadSections(module_sp);
        return IterationAction::Continue; // Keep iterating
      });
      continue;
    }

    // Get or create the module from the module spec.
    ModuleSP module_sp = target.GetOrCreateModule(module_spec,
                                                  /*notify=*/true);
    if (!module_sp && host_loader)
      return llvm::createStringError("Failed to load GPU module %s",
                                     info.pathname.c_str());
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
            LLDB_LOG(log, "Loading module \"{0}\" section \"{1} to {2:x}",
                     info.pathname, section_sp->GetName(), sect.load_address);
            changed = target.SetSectionLoadAddress(
                section_sp, sect.load_address, warn_multiple);
          } else {
            return llvm::createStringError("Failed to find GPU section %s",
                                           sect.names.back().c_str());
          }
        }
      } else {
        // Neither info.load_address nor info.loaded_sections were set. Load
        // this binary at the file addresses with no offset.
        module_sp->SetLoadAddress(target, 0, true /*value_is_offset*/, changed);
      }
      // A retry can have the same load address after a failed site write.
      if (changed || host_loader) {
        LLDB_LOG(log, "Module \"{0}\" was loaded, notifying target",
                 info.pathname);
        loaded_module_list.AppendIfNeeded(module_sp);
      }
    }
  }
  target.ModulesDidLoad(loaded_module_list);
  // ModulesDidLoad logs site insertion failures without returning them.
  // Only locations in this update need a site before the host can run.
  if (host_loader && loaded_module_list.GetSize()) {
    for (const auto &bp : target.GetBreakpointList().Breakpoints()) {
      for (size_t i = 0; i < bp->GetNumLocations(false); ++i) {
        auto loc = bp->GetLocationAtIndex(i, false);
        if (loc && loc->IsEnabled() && !loc->IsResolved() &&
            loaded_module_list.FindModule(loc->GetAddress().GetModule().get()))
          return llvm::createStringError(
              "Failed to install GPU breakpoint %d.%d", bp->GetID(),
              loc->GetID());
      }
    }
  }
  m_need_full_list = false;
  return llvm::Error::success();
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
