add_subdirectory(Mock)

if(LLDB_ENABLE_INTELGT_PLUGIN)
  add_subdirectory(IntelGT)
endif()
