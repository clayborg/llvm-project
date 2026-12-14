add_lldb_unittest(ObjectContainerTests
  ObjectContainerClangOffloadBundleTest.cpp
  ObjectContainerLLVMOffloadBinaryTest.cpp

  LINK_COMPONENTS
    Object
    Support
  LINK_LIBS
    lldbPluginObjectContainerClangOffloadBundle
    lldbPluginObjectContainerLLVMOffloadBinary
    lldbPluginObjectFileELF
    lldbCore
    lldbUtilityHelpers
    LLVMTestingSupport
  )
