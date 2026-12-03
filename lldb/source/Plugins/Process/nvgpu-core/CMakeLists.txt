include(SetupCUDA)

add_lldb_library(lldbPluginProcessNVGPUCore PLUGIN
  CudbgEntryParser.cpp
  ProcessNVGPUCore.cpp
  RegisterContextNVGPUCore.cpp
  SectionUtils.cpp
  ThreadNVGPUCore.cpp
  UnwindNVGPUCore.cpp

  LINK_COMPONENTS
    BinaryFormat
    Object
    Support
  LINK_LIBS
    lldbCore
    lldbTarget
    lldbUtility
    lldbUtilityNVGPU
    lldbPluginObjectFileELF
  )

target_include_directories(lldbPluginProcessNVGPUCore PRIVATE
  "${LLDB_SOURCE_DIR}/source"
  )

lldb_add_cuda_include_dirs(lldbPluginProcessNVGPUCore PRIVATE)
