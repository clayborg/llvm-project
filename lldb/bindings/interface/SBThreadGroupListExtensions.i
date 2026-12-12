%extend lldb::SBThreadGroupList {
#ifdef SWIGPYTHON
    %pythoncode %{
        def __iter__(self):
            '''Iterate over all groups in a lldb.SBThreadGroupList object.'''
            return lldb_iter(self, 'GetSize', 'GetGroupAtIndex')

        def __len__(self):
            '''Return the number of groups in a lldb.SBThreadGroupList object.'''
            return self.GetSize()
    %}
#endif
}
