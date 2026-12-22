"""
Test that SBValue::GetPointeeData() returns only the bytes it read.
"""

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class ValuePointeeDataTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    @skipIfWindows  # Uses mmap and munmap.
    def test_partial_read(self):
        """A read that stops at an unmapped page returns only what it read."""
        self.build()
        _, _, thread, _ = lldbutil.run_to_source_breakpoint(
            self, "break here", lldb.SBFileSpec("main.c")
        )
        tail = thread.GetFrameAtIndex(0).FindVariable("tail")
        self.assertTrue(tail.IsValid())

        # tail points to the last 3 readable bytes before an unmapped page.
        data = tail.GetPointeeData(0, 8)
        self.assertEqual(data.GetByteSize(), 3)
        error = lldb.SBError()
        self.assertEqual(data.ReadRawData(error, 0, 3), b"abc")
        self.assertSuccess(error)
        self.assertEqual(tail.GetSummary(), '"abc"')
