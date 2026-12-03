include(SetupCUDA)

add_lldb_library(lldbUtilityNVGPU
  CUDAAddressSpaces.cpp
  CUDADebuggerAPIVersion.cpp
  CUDAException.cpp
  CubinName.cpp
  SASSRegisterInfo.cpp
  ThreadCoords.cpp
  ThreadName.cpp

  LINK_COMPONENTS
    DebugInfoDWARF
    Demangle
    Object
    Support
  LINK_LIBS
    lldbUtility
    ${LLDB_SYSTEM_LIBS}
  )

lldb_add_cuda_include_dirs(lldbUtilityNVGPU PRIVATE)
