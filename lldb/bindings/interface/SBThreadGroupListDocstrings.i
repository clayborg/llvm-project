%feature("docstring",
"Represents the groups one group-by produces for the threads of a process at
one stop. See :py:meth:`SBProcess.GetThreadGroups`.

SBThreadGroupList supports group iteration. For example, ::

    error = lldb.SBError()
    for group in process.GetThreadGroups('location', error):
        print(group.GetNumThreads(), group.GetLineEntry())
"
) lldb::SBThreadGroupList;
