%extend lldb::SBThreadGroup {
#ifdef SWIGPYTHON
    %pythoncode %{
        def __iter__(self):
            '''Iterate over all threads in a lldb.SBThreadGroup object.'''
            return lldb_iter(self, 'GetNumThreads', 'GetThreadAtIndex')

        def __len__(self):
            '''Return the number of threads in a lldb.SBThreadGroup object.'''
            return self.GetNumThreads()
    %}
#endif
}
