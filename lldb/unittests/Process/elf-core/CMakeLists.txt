add_lldb_unittest(ProcessElfCoreTests
  ThreadElfCoreTest.cpp

  LINK_COMPONENTS
    Support
  LINK_LIBS
    lldbCore
    lldbHost
    lldbUtilityHelpers
    lldbPluginProcessElfCore

    LLVMTestingSupport
  )
