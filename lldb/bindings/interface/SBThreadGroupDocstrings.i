%feature("docstring",
"Represents one group of the threads of a process at a stop: threads that share
a stop reason, a location, or whatever the group-by of its list keys on.

SBThreadGroup supports thread iteration. For example, ::

    for thread in group:
        print(thread)
"
) lldb::SBThreadGroup;
