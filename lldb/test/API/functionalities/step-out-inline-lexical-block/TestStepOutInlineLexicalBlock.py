"""Step out of an inline function that calls another function inside a loop."""

import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.lldbtest import TestBase


class TestStepOutInlineLexicalBlock(TestBase):
    def test_step_out(self):
        self.build()
        _, _, thread, _ = lldbutil.run_to_source_breakpoint(
            self, "break here", lldb.SBFileSpec("main.c")
        )
        self.assertTrue(thread.GetFrameAtIndex(0).IsInlined())
        # Step into the call so LLDB has to recognize the loop as part of accum.
        self.runCmd("settings set target.use-fast-stepping false")
        thread.StepOut()
        self.assertEqual(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        self.assertEqual(thread.GetFrameAtIndex(0).GetFunctionName(), "main")
