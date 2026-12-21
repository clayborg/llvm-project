add_lldb_library(lldbPluginPlatformAMDGPU PLUGIN
  CommandObjectProcessQueue.cpp
  PlatformAMDGPU.cpp

   LINK_LIBS
    lldbBreakpoint
    lldbCore
    lldbHost
    lldbInterpreter
    lldbTarget
    lldbPluginPlatformPOSIX
  )
