//===-- ProcessAmdGpuCore.cpp
//------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cinttypes>
#include <memory>

#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/ObjectFile/Placeholder/ObjectFilePlaceholder.h"
#include "Plugins/Process/elf-core/ProcessElfCore.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Target/MemoryRegionInfo.h"
#include "lldb/Utility/AmdDbgApiUtils.h"
#include "lldb/Utility/AmdGpuAddressSpaces.h"
#include "lldb/Utility/AmdGpuCoreUtils.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Threading.h"

#include "ProcessAmdGpuCore.h"
#include "ThreadAMDGPU.h"

using namespace lldb_private;
using namespace lldb;

LLDB_PLUGIN_DEFINE(ProcessAmdGpuCore)

namespace {

enum DbgApiLogLevel {
  eDbgApiLogLevelNone = 0,
  eDbgApiLogLevelFatal = 1,
  eDbgApiLogLevelWarning = 2,
  eDbgApiLogLevelInfo = 3,
  eDbgApiLogLevelTrace = 4,
  eDbgApiLogLevelVerbose = 5,
};

static constexpr OptionEnumValueElement g_dbgapi_log_level_values[] = {
    {eDbgApiLogLevelNone, "none", "No logging from AMD debug API"},
    {eDbgApiLogLevelFatal, "fatal", "Fatal errors only"},
    {eDbgApiLogLevelWarning, "warning",
     "Warnings and fatal errors (default)"},
    {eDbgApiLogLevelInfo, "info", "Informational messages"},
    {eDbgApiLogLevelTrace, "trace", "Full API call tracing"},
    {eDbgApiLogLevelVerbose, "verbose", "Verbose debug output"},
};

#define LLDB_PROPERTIES_processamdgpucore
#include "ProcessAmdGpuCoreProperties.inc"

enum {
#define LLDB_PROPERTIES_processamdgpucore
#include "ProcessAmdGpuCorePropertiesEnum.inc"
};

class PluginProperties : public Properties {
public:
  static llvm::StringRef GetSettingName() {
    return ProcessAmdGpuCore::GetPluginNameStatic();
  }

  PluginProperties() : Properties() {
    m_collection_sp = std::make_shared<OptionValueProperties>(GetSettingName());
    m_collection_sp->Initialize(g_processamdgpucore_properties);
    m_collection_sp->SetValueChangedCallback(ePropertyDbgApiLogLevel, [this] {
      amd_dbgapi_set_log_level(
          static_cast<amd_dbgapi_log_level_t>(GetDbgApiLogLevel()));
    });
  }

  ~PluginProperties() override = default;

  DbgApiLogLevel GetDbgApiLogLevel() const {
    const uint32_t idx = ePropertyDbgApiLogLevel;
    return GetPropertyAtIndexAs<DbgApiLogLevel>(
        idx, static_cast<DbgApiLogLevel>(
                 g_processamdgpucore_properties[idx].default_uint_value));
  }
};

} // namespace

static PluginProperties &GetGlobalPluginProperties() {
  static PluginProperties g_settings;
  return g_settings;
}

llvm::StringRef ProcessAmdGpuCore::GetPluginDescriptionStatic() {
  return "ELF amd gpu core dump plug-in.";
}

void ProcessAmdGpuCore::Initialize() {
  static llvm::once_flag g_once_flag;

  llvm::call_once(g_once_flag, []() {
    // Register as GPU Process plugin (for merged CPU+GPU cores)
    // AMD only supports merged mode, not standalone GPU-only cores
    ProcessElfEmbeddedCore::RegisterEmbeddedCorePlugin(
        GetPluginNameStatic(), GetPluginDescriptionStatic(), CreateInstance,
        DebuggerInitialize);
  });
}

void ProcessAmdGpuCore::Terminate() {
  ProcessElfEmbeddedCore::UnregisterEmbeddedCorePlugin(
      ProcessAmdGpuCore::CreateInstance);
}

void ProcessAmdGpuCore::DebuggerInitialize(Debugger &debugger) {
  if (!PluginManager::GetSettingForProcessPlugin(
          debugger, PluginProperties::GetSettingName())) {
    PluginManager::CreateSettingForProcessPlugin(
        debugger, GetGlobalPluginProperties().GetValueProperties(),
        "Properties for the amdgpu-core process plug-in.",
        /*is_global_setting=*/true);
  }
}

static std::optional<CoreNote>
GetAmdGpuNote(std::shared_ptr<ProcessElfCore> cpu_core_process) {
  const auto &notes = cpu_core_process->GetCoreNotes();
  auto it = std::find_if(notes.begin(), notes.end(), [](const CoreNote &note) {
    return note.info.n_name == "AMDGPU" &&
           note.info.n_type == llvm::ELF::NT_AMDGPU_KFD_CORE_STATE;
  });

  if (it != notes.end()) {
    return *it;
  }
  return std::nullopt;
}

std::shared_ptr<ProcessElfEmbeddedCore> ProcessAmdGpuCore::CreateInstance(
    std::shared_ptr<ProcessElfCore> cpu_core_process,
    lldb::ListenerSP listener_sp, const FileSpec *crash_file) {
  // Check if this core file has AMD GPU notes (type 33 =
  // NT_AMDGPU_KFD_CORE_STATE)
  if (!GetAmdGpuNote(cpu_core_process).has_value()) {
    return nullptr;
  }
  llvm::Expected<lldb::TargetSP> gpu_target_or_err =
      CreateEmbeddedCoreTarget(cpu_core_process->GetTarget().GetDebugger());
  if (!gpu_target_or_err) {
    LLDB_LOGF(GetLog(LLDBLog::Process), "Failed to create GPU target: %s",
              llvm::toString(gpu_target_or_err.takeError()).c_str());
    return nullptr;
  }

  TargetSP gpu_target_sp = *gpu_target_or_err;
  auto gpu_process_sp = std::make_shared<ProcessAmdGpuCore>(
      cpu_core_process, gpu_target_sp, listener_sp, *crash_file);
  if (!gpu_process_sp) {
    LLDB_LOGF(GetLog(LLDBLog::Process), "Failed to create GPU process");
    return nullptr;
  }
  // Associate the GPU process on the GPU target (this is critical!)
  gpu_target_sp->SetProcessSP(gpu_process_sp);

  // Set up the CPU-GPU connection
  cpu_core_process->GetTarget().SetGPUPluginTarget(
      gpu_process_sp->GetPluginName(), gpu_target_sp);

  // Inherit the CPU (host) target's executable search paths. The GPU target is
  // created fresh and would otherwise start with an empty
  // target.exec-search-paths. GPU code objects are file-backed by the host
  // shared library that embeds them (e.g. libcaffe2_ATen-hip.so), so without
  // these search paths LoadCore() below cannot locate the host binary by
  // basename and the GPU modules stay (*) placeholders -- even when the host
  // binary has already been downloaded onto the CPU target's search paths.
  auto &cpu_target = cpu_core_process->GetTarget();
  auto cpu_search_paths = cpu_target.GetExecutableSearchPaths();
  for (size_t i = 0; i < cpu_search_paths.GetSize(); ++i)
    gpu_target_sp->AppendExecutableSearchPaths(
        cpu_search_paths.GetFileSpecAtIndex(i));

  // Load the GPU core - report errors to user if loading fails
  Status error = gpu_process_sp->LoadCore();
  if (error.Fail()) {
    cpu_core_process->GetTarget().GetDebugger().ReportError(
        llvm::formatv("Failed to load AMD GPU core: {0}", error.AsCString()));
    return nullptr;
  }

  return gpu_process_sp;
}

// Destructor
ProcessAmdGpuCore::~ProcessAmdGpuCore() {
  if (m_gpu_pid.handle != AMD_DBGAPI_PROCESS_NONE.handle) {
    amd_dbgapi_status_t status = amd_dbgapi_process_detach(m_gpu_pid);
    if (status != AMD_DBGAPI_STATUS_SUCCESS) {
      LLDB_LOGF(GetLog(LLDBLog::Process), "Failed to detach from process: %d",
                status);
    }
    m_gpu_pid = AMD_DBGAPI_PROCESS_NONE;
    status = amd_dbgapi_finalize();
    assert(status == AMD_DBGAPI_STATUS_SUCCESS);
  }
}

static amd_dbgapi_status_t amd_dbgapi_client_process_get_info_callback(
    amd_dbgapi_client_process_id_t client_process_id,
    amd_dbgapi_client_process_info_t query, size_t value_size, void *value) {
  ProcessAmdGpuCore *process =
      reinterpret_cast<ProcessAmdGpuCore *>(client_process_id);
  lldb::pid_t pid = process->GetID();
  LLDB_LOGF(GetLog(LLDBLog::Process),
            "amd_dbgapi_client_process_get_info_callback callback, with query "
            "%d, pid %lu",
            query, (unsigned long)pid);
  switch (query) {
  case AMD_DBGAPI_CLIENT_PROCESS_INFO_OS_PID: {
    /* AMD debug API expects AMD_DBGAPI_STATUS_ERROR_NOT_AVAILABLE
            for coredump.*/
    return AMD_DBGAPI_STATUS_ERROR_NOT_AVAILABLE;
  }
  case AMD_DBGAPI_CLIENT_PROCESS_INFO_CORE_STATE: {
    amd_dbgapi_core_state_data_t *core_state_data =
        (amd_dbgapi_core_state_data_t *)value;
    std::optional<CoreNote> amd_gpu_note_opt =
        GetAmdGpuNote(process->GetCpuProcess());

    if (!amd_gpu_note_opt.has_value())
      return AMD_DBGAPI_STATUS_ERROR_NOT_AVAILABLE;

    void *core_state = malloc(amd_gpu_note_opt->data.GetByteSize());
    amd_gpu_note_opt->data.CopyData(0, amd_gpu_note_opt->data.GetByteSize(),
                                    core_state);
    core_state_data->size = amd_gpu_note_opt->data.GetByteSize();
    core_state_data->data = core_state;
    core_state_data->endianness =
        amd_gpu_note_opt->data.GetByteOrder() == lldb::eByteOrderLittle
            ? AMD_DBGAPI_ENDIAN_LITTLE
            : AMD_DBGAPI_ENDIAN_BIG;
    return AMD_DBGAPI_STATUS_SUCCESS;
  }
  }
}

static amd_dbgapi_status_t amd_dbgapi_insert_breakpoint_callback(
    amd_dbgapi_client_process_id_t client_process_id,
    amd_dbgapi_global_address_t address,
    amd_dbgapi_breakpoint_id_t breakpoint_id) {
  Log *log = GetLog(LLDBLog::Process);
  LLDB_LOGF(log, "insert_breakpoint callback at address: 0x%" PRIx64, address);
  // TODO: should not be called for coredump.
  return AMD_DBGAPI_STATUS_ERROR_NOT_IMPLEMENTED;
}

/* remove_breakpoint callback.  */

static amd_dbgapi_status_t amd_dbgapi_remove_breakpoint_callback(
    amd_dbgapi_client_process_id_t client_process_id,
    amd_dbgapi_breakpoint_id_t breakpoint_id) {
  LLDB_LOGF(GetLog(LLDBLog::Process), "remove_breakpoint callback for %" PRIu64,
            breakpoint_id.handle);
  return AMD_DBGAPI_STATUS_ERROR_NOT_IMPLEMENTED;
}

/* xfer_global_memory callback.  */

static amd_dbgapi_status_t amd_dbgapi_xfer_global_memory_callback(
    amd_dbgapi_client_process_id_t client_process_id,
    amd_dbgapi_global_address_t global_address, amd_dbgapi_size_t *value_size,
    void *read_buffer, const void *write_buffer) {
  LLDB_LOGF(GetLog(LLDBLog::Process),
            "xfer_global_memory callback for address: 0x%" PRIx64,
            global_address);
  ProcessAmdGpuCore *process =
      reinterpret_cast<ProcessAmdGpuCore *>(client_process_id);
  if (!process)
    return AMD_DBGAPI_STATUS_ERROR_NOT_AVAILABLE;

  // Write operations are not supported for core files (which are read-only)
  // Return ERROR_NOT_SUPPORTED to explicitly indicate this is not allowed
  if (write_buffer != nullptr) {
    LLDB_LOGF(GetLog(LLDBLog::Process),
              "xfer_global_memory callback: write operation not supported for "
              "read-only core file (address=0x%" PRIx64 ", size=%zu)",
              global_address, *value_size);
    return AMD_DBGAPI_STATUS_ERROR_NOT_SUPPORTED;
  }

  Status error;
  std::shared_ptr<Process> cpu_process_sp = process->GetCpuProcess();
  if (!cpu_process_sp) {
    LLDB_LOGF(GetLog(LLDBLog::Process),
              "xfer_global_memory callback failed to get cpu process");
    return AMD_DBGAPI_STATUS_ERROR_NOT_AVAILABLE;
  }
  size_t ret = cpu_process_sp->ReadMemory(global_address, read_buffer,
                                          *value_size, error);
  // dbgapi expects MEMORY_ACCESS when no bytes were read. It answers other
  // error statuses with AMD_DBGAPI_STATUS_FATAL.
  if (ret == 0 && *value_size > 0) {
    *value_size = 0;
    return AMD_DBGAPI_STATUS_ERROR_MEMORY_ACCESS;
  }
  *value_size = ret;
  return AMD_DBGAPI_STATUS_SUCCESS;
}

static void amd_dbgapi_log_message_callback(amd_dbgapi_log_level_t level,
                                            const char *message) {
  LLDB_LOGF(GetLog(LLDBLog::Process), "ROCdbgapi [%d]: %s", level, message);
}

static amd_dbgapi_callbacks_t s_dbgapi_callbacks = {
    malloc,
    free,
    amd_dbgapi_client_process_get_info_callback,
    amd_dbgapi_insert_breakpoint_callback,
    amd_dbgapi_remove_breakpoint_callback,
    amd_dbgapi_xfer_global_memory_callback,
    amd_dbgapi_log_message_callback,
};

static llvm::Expected<amd_dbgapi_architecture_id_t>
GetArchitectureForWave(amd_dbgapi_wave_id_t wave_id) {
  amd_dbgapi_architecture_id_t architecture_id;
  amd_dbgapi_status_t status =
      amd_dbgapi_wave_get_info(wave_id, AMD_DBGAPI_WAVE_INFO_ARCHITECTURE,
                               sizeof(architecture_id), &architecture_id);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    return llvm::createStringError(
        "amd_dbgapi_wave_get_info(ARCHITECTURE) failed for wave %" PRIu64
        ": %s",
        wave_id.handle, AmdDbgApiStatusToString(status));
  return architecture_id;
}

bool ProcessAmdGpuCore::initRocm() {
  // Set the dbgapi log level before initialize so that log messages during
  // initialization are captured. Environment variable takes precedence,
  // then the LLDB setting, then default to warning.
  // Env: AMD_DBGAPI_LOG_LEVEL=verbose
  // Setting: settings set plugin.process.amdgpu-core.dbgapi-log-level verbose
  amd_dbgapi_log_level_t log_level =
      GetAmdDbgApiLogLevelFromEnv().value_or(static_cast<amd_dbgapi_log_level_t>(
          GetGlobalPluginProperties().GetDbgApiLogLevel()));
  amd_dbgapi_set_log_level(log_level);

  // Initialize AMD Debug API with callbacks
  amd_dbgapi_status_t status = amd_dbgapi_initialize(&s_dbgapi_callbacks);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(LLDBLog::Process), "Failed to initialize AMD debug API");
    return false;
  }

  // Attach to the process with AMD Debug API
  status = amd_dbgapi_process_attach(
      reinterpret_cast<amd_dbgapi_client_process_id_t>(
          this), // Use pid_ as client_process_id
      &m_gpu_pid);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(LLDBLog::Process),
              "Failed to attach to process with AMD debug API: %d", status);
    amd_dbgapi_finalize();
    return false;
  }

  llvm::Expected<amd_dbgapi_architecture_id_t> architecture_id =
      QueryAmdGpuArchitectureFromFirstAgent(
          m_gpu_pid, s_dbgapi_callbacks.deallocate_memory);
  if (!architecture_id) {
    LLDB_LOG_ERROR(GetLog(LLDBLog::Process), architecture_id.takeError(),
                   "Failed to query AMD GPU architecture: {0}");
    return false;
  }
  m_architecture_id = *architecture_id;

  // Pointers without an address space hold generic (flat) addresses.
  m_address_spaces.push_back({"generic", (uint64_t)DW_ASPACE_AMDGPU::generic,
                              /*is_thread_specific=*/true,
                              /*flat_aperture=*/std::nullopt,
                              /*is_pointee_default=*/true});
  m_address_spaces.push_back({"region", (uint64_t)DW_ASPACE_AMDGPU::region,
                              /*is_thread_specific=*/false});
  m_address_spaces.push_back({"local", (uint64_t)DW_ASPACE_AMDGPU::local,
                              /*is_thread_specific=*/true});
  m_address_spaces.push_back({"private_lane",
                              (uint64_t)DW_ASPACE_AMDGPU::private_lane,
                              /*is_thread_specific=*/true});
  m_address_spaces.push_back({"private_wave",
                              (uint64_t)DW_ASPACE_AMDGPU::private_wave,
                              /*is_thread_specific=*/true});

  return true;
}

const ArchSpec &ProcessAmdGpuCore::GetArchitecture() {
  // Query the subtype from the dbgapi.
  uint32_t cpu_subtype = 0;
  amd_dbgapi_status_t status = amd_dbgapi_architecture_get_info(
      m_architecture_id, AMD_DBGAPI_ARCHITECTURE_INFO_ELF_AMDGPU_MACHINE,
      sizeof(cpu_subtype), &cpu_subtype);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(LLDBLog::Process),
              "amd_dbgapi_architecture_get_info failed: %d", status);
  }

  m_arch = ArchSpec(eArchTypeELF, llvm::ELF::EM_AMDGPU, cpu_subtype);
  m_arch.MergeFrom(ArchSpec("amdgcn-amd-amdhsa"));
  return m_arch;
}

// Process Control
Status ProcessAmdGpuCore::DoLoadCore() {
  if (!initRocm()) {
    return Status::FromErrorString(
        "Failed to initialize AMD ROCm debug API. Please ensure ROCm is "
        "properly installed and the core file contains valid GPU state.");
  }

  GetTarget().SetArchitecture(GetArchitecture());

  // Process pending events from the dbgapi. After attach, the dbgapi queues
  // events for runtime state and code object list updates. Processing these
  // events triggers LoadModules() for CODE_OBJECT_LIST_UPDATED and detects
  // version mismatches via RUNTIME events.
  return ProcessPendingEvents();
}

Status ProcessAmdGpuCore::ProcessPendingEvents() {
  Log *log = GetLog(LLDBLog::Process);
  Status error;

  amd_dbgapi_event_id_t event_id;
  amd_dbgapi_event_kind_t event_kind;
  amd_dbgapi_status_t status = amd_dbgapi_process_next_pending_event(
      m_gpu_pid, &event_id, &event_kind);

  while (status == AMD_DBGAPI_STATUS_SUCCESS &&
         event_id.handle != AMD_DBGAPI_EVENT_NONE.handle) {
    LLDB_LOGF(log, "ProcessAmdGpuCore::ProcessPendingEvents: event kind %d",
              event_kind);

    switch (event_kind) {
    case AMD_DBGAPI_EVENT_KIND_RUNTIME: {
      amd_dbgapi_runtime_state_t runtime_state;
      if (llvm::Error err = RunAmdDbgApiCommand([&] {
            return amd_dbgapi_event_get_info(
                event_id, AMD_DBGAPI_EVENT_INFO_RUNTIME_STATE,
                sizeof(runtime_state), &runtime_state);
          })) {
        LLDB_LOG_ERROR(log, std::move(err),
                       "Failed to get runtime state from event: {0}");
        break;
      }
      switch (runtime_state) {
      case AMD_DBGAPI_RUNTIME_STATE_LOADED_SUCCESS: {
        LLDB_LOGF(log, "AMD GPU runtime loaded successfully, loading modules");
        llvm::Error load_error = LoadModules();
        if (load_error)
          error = Status::FromError(std::move(load_error));
        break;
      }
      case AMD_DBGAPI_RUNTIME_STATE_UNLOADED:
        LLDB_LOGF(log, "AMD GPU runtime unloaded");
        break;
      case AMD_DBGAPI_RUNTIME_STATE_LOADED_ERROR_RESTRICTION: {
        uint32_t major, minor, patch;
        amd_dbgapi_get_version(&major, &minor, &patch);
        std::string msg = llvm::formatv(
            "AMD GPU runtime version in the core file is not supported by "
            "the installed ROCm debug API (librocm-dbgapi v{0}.{1}.{2}). "
            "GPU code objects will not be available. Please upgrade ROCm.",
            major, minor, patch);
        LLDB_LOGF(log, "%s", msg.c_str());
        GetTarget().GetDebugger().ReportError(msg);
        break;
      }
      }
      break;
    }
    case AMD_DBGAPI_EVENT_KIND_CODE_OBJECT_LIST_UPDATED: {
      LLDB_LOGF(log, "Code object list updated, loading modules");
      llvm::Error load_error = LoadModules();
      if (load_error)
        error = Status::FromError(std::move(load_error));
      break;
    }
    default:
      LLDB_LOGF(log, "Unknown event kind: %d", event_kind);
      break;
    }

    amd_dbgapi_event_processed(event_id);
    status = amd_dbgapi_process_next_pending_event(m_gpu_pid, &event_id,
                                                   &event_kind);
  }

  return error;
}

lldb_private::DynamicLoader *ProcessAmdGpuCore::GetDynamicLoader() {
  // We load modules directly in DoLoadCore, so no dynamic loader is needed
  return nullptr;
}

llvm::Error ProcessAmdGpuCore::LoadModules() {
  Log *log = GetLog(LLDBLog::Process);
  LLDB_LOGF(log, "ProcessAmdGpuCore::LoadModules()");

  amd_dbgapi_code_object_id_t *code_object_list;
  size_t count;

  amd_dbgapi_status_t status = amd_dbgapi_process_code_object_list(
      m_gpu_pid, &count, &code_object_list, nullptr);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(log, "Failed to get code object list: %d", status);
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "Failed to get code object list: %d",
                                   status);
  }

  // Ensure code_object_list is always freed
  auto code_object_cleanup =
      llvm::make_scope_exit([code_object_list]() { free(code_object_list); });

  Target &target = GetTarget();
  ModuleList loaded_modules;

  for (size_t i = 0; i < count; ++i) {
    uint64_t l_addr;
    char *uri_bytes;

    status = amd_dbgapi_code_object_get_info(
        code_object_list[i], AMD_DBGAPI_CODE_OBJECT_INFO_LOAD_ADDRESS,
        sizeof(l_addr), &l_addr);
    if (status != AMD_DBGAPI_STATUS_SUCCESS)
      continue;

    status = amd_dbgapi_code_object_get_info(
        code_object_list[i], AMD_DBGAPI_CODE_OBJECT_INFO_URI_NAME,
        sizeof(uri_bytes), &uri_bytes);
    if (status != AMD_DBGAPI_STATUS_SUCCESS)
      continue;

    LLDB_LOGF(log, "Code object %zu: %s at address %" PRIu64, i, uri_bytes,
              l_addr);

    // Use the shared ParseLibraryInfo function
    AmdGpuCodeObject code_object(uri_bytes, l_addr, true);
    std::optional<GPUDynamicLoaderLibraryInfo> lib_info =
        ParseLibraryInfo(code_object);
    if (!lib_info) {
      LLDB_LOGF(log, "Failed to parse URI for code object %zu: %s", i,
                uri_bytes);
      continue;
    }

    LLDB_LOGF(log,
              "Parsed library: path=%s, load_addr=0x%" PRIx64
              ", native_memory_address=%" PRIu64 ", native_memory_size=%" PRIu64
              ", file_offset=%" PRIu64 ", file_size=%" PRIu64,
              lib_info->pathname.c_str(), lib_info->load_address.value_or(0),
              lib_info->native_memory_address.value_or(0),
              lib_info->native_memory_size.value_or(0),
              lib_info->file_offset.value_or(0),
              lib_info->file_size.value_or(0));

    // Load the module
    std::shared_ptr<DataBufferHeap> data_sp;

    // Read the object file from memory if available
    if (lib_info->native_memory_address.has_value() &&
        lib_info->native_memory_size.has_value()) {
      lldb::addr_t native_mem_addr = lib_info->native_memory_address.value();
      lldb::addr_t native_mem_size = lib_info->native_memory_size.value();

      LLDB_LOG(log, "Reading \"{0}\" from memory at {1:x}", lib_info->pathname,
               native_mem_addr);

      TargetSP cpu_target_sp = target.GetNativeTargetForGPU();
      ProcessSP cpu_process_sp =
          cpu_target_sp ? cpu_target_sp->GetProcessSP() : nullptr;
      if (cpu_process_sp) {
        data_sp = std::make_shared<DataBufferHeap>(native_mem_size, 0);
        Status error;
        const size_t bytes_read = cpu_process_sp->ReadMemory(
            native_mem_addr, data_sp->GetBytes(), data_sp->GetByteSize(),
            error);
        if (bytes_read != native_mem_size) {
          LLDB_LOG(log, "Failed to read \"{0}\" from memory at {1:x}: {2}",
                   lib_info->pathname, native_mem_addr, error);
          data_sp.reset(); // Fall through to try file or placeholder
        }
      } else {
        LLDB_LOG(log, "No CPU process available to read \"{0}\" from memory",
                 lib_info->pathname);
      }
    }

    // Name a memory:// code object from its NT_FILE backing file (e.g. an
    // AOTInductor .hsaco) instead of the synthetic "amd_memory_kernel[...]" --
    // even if the file is absent here, so the placeholder keeps a real name.
    FileSpec module_file(lib_info->pathname);
    if (lib_info->native_memory_address.has_value()) {
      if (std::shared_ptr<ProcessElfCore> cpu_core = GetCpuProcess()) {
        MemoryRegionInfo region_info;
        if (cpu_core
                ->GetMemoryRegionInfo(lib_info->native_memory_address.value(),
                                      region_info)
                .Success() &&
            region_info.GetName()) {
          module_file = FileSpec(region_info.GetName().GetStringRef());
          LLDB_LOG(log, "Named \"{0}\" from backing file: {1}",
                   lib_info->pathname, module_file.GetPath());
        }
      }
    }

    // Create a module specification from the info we got.
    UUID uuid;
    ModuleSpec module_spec(module_file, uuid, data_sp);

    // Set file offset and size if available
    if (lib_info->file_offset.has_value())
      module_spec.SetObjectOffset(lib_info->file_offset.value());
    if (lib_info->file_size.has_value())
      module_spec.SetObjectSize(lib_info->file_size.value());

    // Get or create the module from the module spec
    ModuleSP module_sp = target.GetOrCreateModule(module_spec,
                                                  /*notify=*/true);
    if (!module_sp) {
      // The module file could not be found on disk. Create a placeholder
      // module so it still shows up in "image list" and can be re-hydrated
      // later (e.g. via a symbol server).
      lldb::addr_t load_addr = lib_info->load_address.value_or(0);
      lldb::addr_t load_size =
          lib_info->native_memory_size.value_or(
              lib_info->file_size.value_or(0));
      if (load_size > 0) {
        LLDB_LOG(log,
                 "Unable to locate module file, creating placeholder for: "
                 "{0} (addr={1:x}, size={2})",
                 lib_info->pathname, load_addr, load_size);
        // Set the architecture so ObjectFilePlaceholder::GetArchitecture()
        // returns a valid ArchSpec (required by CreateModuleFromObjectFile).
        module_spec.GetArchitecture() = target.GetArchitecture();
        module_sp = Module::CreateModuleFromObjectFile<ObjectFilePlaceholder>(
            module_spec, load_addr, load_size);
        if (module_sp) {
          target.GetImages().Append(module_sp, /*notify=*/true);
        }
      } else {
        LLDB_LOG(log, "Unable to locate module file and no size info "
                      "available for placeholder: {0}",
                 lib_info->pathname);
      }
    }

    if (module_sp) {
      LLDB_LOG(log, "Created module for \"{0}\": {1:x}", lib_info->pathname,
               module_sp.get());
      bool changed = false;
      LLDB_LOG(log, "Setting load address for module \"{0}\" to {1:x}",
               lib_info->pathname, lib_info->load_address.value_or(0));

      if (lib_info->load_address.has_value()) {
        // ObjectFilePlaceholder::SetLoadAddress asserts value_is_offset=false
        // because it uses absolute addresses for its section.
        bool is_placeholder =
            module_sp->GetObjectFile() &&
            module_sp->GetObjectFile()->GetPluginName() == "placeholder";
        module_sp->SetLoadAddress(target, lib_info->load_address.value(),
                                  /*value_is_offset=*/!is_placeholder, changed);
        if (changed) {
          LLDB_LOG(log, "Module \"{0}\" was loaded", lib_info->pathname);
          loaded_modules.AppendIfNeeded(module_sp);
        }
      }
    }

    s_dbgapi_callbacks.deallocate_memory(uri_bytes);
  }

  // Notify the target that modules have been loaded
  target.ModulesDidLoad(loaded_modules);

  return llvm::Error::success();
}

bool ProcessAmdGpuCore::DoUpdateThreadList(ThreadList &,
                                           ThreadList &new_thread_list) {
  bool ret = true;
  size_t count;
  amd_dbgapi_wave_id_t *wave_list;

  amd_dbgapi_status_t status =
      amd_dbgapi_process_wave_list(m_gpu_pid, &count, &wave_list, nullptr);
  if (status != AMD_DBGAPI_STATUS_SUCCESS) {
    LLDB_LOGF(GetLog(LLDBLog::Process),
              "amd_dbgapi_process_wave_list failed with status %d", status);
    return false;
  }

  // Ensure wave_list is always freed, even if we return early
  auto wave_list_cleanup =
      llvm::make_scope_exit([wave_list]() { free(wave_list); });

  for (size_t i = 0; i < count; ++i) {
    amd_dbgapi_architecture_id_t architecture_id = m_architecture_id;
    llvm::Expected<amd_dbgapi_architecture_id_t> wave_architecture_id =
        GetArchitectureForWave(wave_list[i]);
    if (wave_architecture_id)
      architecture_id = *wave_architecture_id;
    else
      LLDB_LOG_ERROR(GetLog(LLDBLog::Process), wave_architecture_id.takeError(),
                     "Failed to query AMD GPU wave architecture for wave {1}: "
                     "{0}; falling back to process architecture",
                     wave_list[i].handle);

    auto thread = std::make_unique<ThreadAMDGPU>(
        *this, architecture_id, wave_list[i].handle, wave_list[i]);
    new_thread_list.AddThread(std::move(thread));
  }

  return ret;
}

size_t ProcessAmdGpuCore::DoReadMemory(const ProcessAddress &process_addr,
                                       void *buf, size_t size, Status &error) {
  if (process_addr.IsInDefaultAddressSpace())
    return ProcessElfEmbeddedCore::DoReadMemory(process_addr, buf, size, error);

  Log *log = GetLog(LLDBLog::Process);
  const lldb::addr_t addr = process_addr.GetValue();
  const lldb::addr_space_t addr_space = process_addr.GetAddressSpace();
  LLDB_LOGF(log,
            "ProcessAmdGpuCore::DoReadMemory(addr=0x%" PRIx64
            ", space_id=%" PRIu64 ", size=%zu)",
            addr, addr_space, size);

  amd_dbgapi_address_space_id_t address_space_id;
  llvm::Error err = RunAmdDbgApiCommand([&] {
    return amd_dbgapi_dwarf_address_space_to_address_space(
        m_architecture_id, addr_space, &address_space_id);
  });
  if (err) {
    std::string err_str = llvm::toString(std::move(err));
    LLDB_LOGF(log,
              "ProcessAmdGpuCore::DoReadMemory failed to convert DWARF address "
              "space %" PRIu64 ": %s",
              addr_space, err_str.c_str());
    error = Status::FromErrorString(err_str.c_str());
    return 0;
  }

  // A thread-specific address space is read as the given thread sees it, or
  // the selected thread if none is given.
  ThreadSP cur_thread_sp;
  if (std::optional<lldb::tid_t> tid = process_addr.GetThreadID()) {
    cur_thread_sp = GetThreadList().FindThreadByID(*tid);
    if (!cur_thread_sp) {
      LLDB_LOGF(log,
                "ProcessAmdGpuCore::DoReadMemory failed: invalid thread ID "
                "0x%" PRIx64,
                *tid);
      error = Status::FromErrorStringWithFormat("invalid thread ID 0x%" PRIx64,
                                                *tid);
      return 0;
    }
  } else {
    cur_thread_sp = Process::m_thread_list_real.GetSelectedThread();
  }
  if (!cur_thread_sp) {
    LLDB_LOGF(log,
              "ProcessAmdGpuCore::DoReadMemory failed: no selected thread");
    error = Status::FromErrorString("no selected thread");
    return 0;
  }

  ThreadAMDGPU *cur_thread = static_cast<ThreadAMDGPU *>(cur_thread_sp.get());
  amd_dbgapi_wave_id_t wave_id =
      cur_thread->GetWaveId().value_or(AMD_DBGAPI_WAVE_NONE);
  amd_dbgapi_lane_id_t lane_id = 0; // TODO: try to get current lane id.

  err = RunAmdDbgApiCommand([&] {
    return amd_dbgapi_read_memory(m_gpu_pid, wave_id, lane_id, address_space_id,
                                  addr, &size, buf);
  });
  if (err) {
    std::string err_str = llvm::toString(std::move(err));
    LLDB_LOGF(log,
              "ProcessAmdGpuCore::DoReadMemory amd_dbgapi_read_memory failed "
              "(addr=0x%" PRIx64 ", size=%zu): %s",
              addr, size, err_str.c_str());
    error = Status::FromErrorString(err_str.c_str());
    return 0;
  }

  return size;
}

// Converts with dbgapi in the wave and lane DoReadMemory reads in: the thread
// the address belongs to, else the selected thread, and lane 0.
llvm::Expected<lldb::addr_t>
ProcessAmdGpuCore::ConvertAddressSpace(const ProcessAddress &addr,
                                       lldb::addr_space_t to_space) {
  llvm::Expected<AddressSpaceInfo> from_info =
      GetAddressSpaceInfo(addr.GetAddressSpace());
  if (!from_info)
    return from_info.takeError();
  amd_dbgapi_address_space_id_t from_id;
  amd_dbgapi_address_space_id_t to_id;
  if (llvm::Error err = RunAmdDbgApiCommand([&] {
        return amd_dbgapi_dwarf_address_space_to_address_space(
            m_architecture_id, from_info->space_id, &from_id);
      }))
    return std::move(err);
  if (llvm::Error err = RunAmdDbgApiCommand([&] {
        return amd_dbgapi_dwarf_address_space_to_address_space(
            m_architecture_id, to_space, &to_id);
      }))
    return std::move(err);

  ThreadSP thread_sp;
  if (std::optional<lldb::tid_t> tid = addr.GetThreadID())
    thread_sp = GetThreadList().FindThreadByID(*tid);
  if (!thread_sp)
    thread_sp = Process::m_thread_list_real.GetSelectedThread();
  amd_dbgapi_wave_id_t wave_id = AMD_DBGAPI_WAVE_NONE;
  amd_dbgapi_lane_id_t lane_id = AMD_DBGAPI_LANE_NONE;
  if (thread_sp) {
    wave_id = static_cast<ThreadAMDGPU *>(thread_sp.get())
                  ->GetWaveId()
                  .value_or(AMD_DBGAPI_WAVE_NONE);
    if (wave_id.handle != AMD_DBGAPI_WAVE_NONE.handle)
      lane_id = 0; // DoReadMemory reads lane 0 too.
  }

  amd_dbgapi_segment_address_t converted = 0;
  amd_dbgapi_size_t contiguous_bytes = 0;
  if (llvm::Error err = RunAmdDbgApiCommand([&] {
        return amd_dbgapi_convert_address_space(wave_id, lane_id, from_id,
                                                addr.GetValue(), to_id,
                                                &converted, &contiguous_bytes);
      }))
    return std::move(err);
  return converted;
}

void ProcessAmdGpuCore::AddThread(amd_dbgapi_wave_id_t wave_id) {}
