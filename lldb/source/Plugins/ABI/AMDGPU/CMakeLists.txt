add_lldb_library(lldbPluginABIAMDGPU PLUGIN
  ABIAMDGPU.cpp

  LINK_COMPONENTS
    MC
    Support
    TargetParser
  LINK_LIBS
    lldbCore
    lldbInterpreter
    lldbSymbol
    lldbTarget
    lldbValueObject
  )
