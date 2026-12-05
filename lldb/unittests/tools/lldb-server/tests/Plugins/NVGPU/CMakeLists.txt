add_library(NVGPUDebuggerAPITest SHARED TestDebuggerAPI.cpp)
# The late-attach handshake loads libcuda.so.1 by name.
set_target_properties(NVGPUDebuggerAPITest PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  OUTPUT_NAME cuda
  SOVERSION 1
)
lldb_add_cuda_include_dirs(NVGPUDebuggerAPITest PRIVATE)

add_lldb_unittest(LLDBServerNVGPUPluginTests
  PARTIAL_SOURCES_INTENDED
  EventDrainTests.cpp
  ProcessNVGPUTest.cpp

  LINK_COMPONENTS
    Support
  LINK_LIBS
    LLVMTestingSupport
    lldbHost
    lldbTarget
    lldbUtility
    lldbUtilityNVGPU
    lldbPluginProcessGDBRemote
    lldbServerPluginNVGPU
    lldbServerPluginUtils
  )

add_dependencies(LLDBServerNVGPUPluginTests NVGPUDebuggerAPITest)
target_compile_definitions(LLDBServerNVGPUPluginTests PRIVATE
  TEST_DEBUGGER_API_LIBRARY="$<TARGET_FILE:NVGPUDebuggerAPITest>")
target_include_directories(LLDBServerNVGPUPluginTests PRIVATE
  ${LLDB_SOURCE_DIR}/tools/lldb-server
  ${LLDB_SOURCE_DIR}/tools/lldb-server/Plugins/NVGPU
  ${LLDB_SOURCE_DIR}/source)
