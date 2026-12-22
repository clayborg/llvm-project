add_lldb_library(lldbPluginArchitectureAMDGPU PLUGIN
  ArchitectureAMDGPU.cpp

  LINK_COMPONENTS
    Support
  LINK_LIBS
    lldbCore
    lldbTarget
    lldbUtility
  )
