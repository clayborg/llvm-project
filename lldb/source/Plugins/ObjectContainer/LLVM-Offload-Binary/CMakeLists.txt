add_lldb_library(lldbPluginObjectContainerLLVMOffloadBinary PLUGIN
  ObjectContainerLLVMOffloadBinary.cpp

  LINK_COMPONENTS
    Object
    BinaryFormat
  LINK_LIBS
    lldbCore
    lldbHost
    lldbSymbol
    lldbTarget
    lldbUtility
  )
