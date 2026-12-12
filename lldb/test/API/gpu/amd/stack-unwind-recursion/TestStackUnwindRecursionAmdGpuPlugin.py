"""
Unwinding through a recursive device function (AMDGPU plugin, live).

recursion.hip calls rec(11) from rec_kernel and stops in rec(0), 13 frames
deep. Every rec() frame saves its caller's frame pointer in a VGPR lane.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from amdgpu_testcase import *

SOURCE = "recursion.hip"
REC_FRAMES = 12  # rec(0) .. rec(11)


class StackUnwindRecursionAmdGpuTestCase(AmdGpuTestCaseBase):
    def run_to_base_case(self) -> lldb.SBThread:
        """Build, launch, and stop in rec(0)."""
        self.build()
        gpu_threads = self.run_to_gpu_breakpoint(SOURCE, "// GPU BREAKPOINT")
        self.assertTrue(gpu_threads, "GPU should be stopped at the breakpoint")
        self.select_gpu()
        return gpu_threads[0]

    def test_backtrace(self):
        """The backtrace has every rec() frame, then the kernel."""
        thread = self.run_to_base_case()
        self.assertEqual(thread.GetNumFrames(), REC_FRAMES + 1)
        for i in range(REC_FRAMES):
            frame = thread.GetFrameAtIndex(i)
            self.assertIn("rec", frame.GetFunctionName())
            self.assertEqual(frame.FindVariable("n").GetValueAsSigned(), i)
        self.assertIn(
            "rec_kernel", thread.GetFrameAtIndex(REC_FRAMES).GetFunctionName()
        )

    def test_step_out(self):
        """Stepping out of rec(0) returns to rec(1)."""
        thread = self.run_to_base_case()
        listener = self.prepare_for_gpu_step()
        self.assertTrue(self.gpu_process.SetSelectedThread(thread))

        error = lldb.SBError()
        thread.StepOut(error)
        self.assertSuccess(error, "step out of rec(0)")
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning, lldb.eStateStopped]
        )

        thread = self.gpu_process.GetSelectedThread()
        self.assertEqual(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        self.assertEqual(
            thread.GetFrameAtIndex(0).FindVariable("n").GetValueAsSigned(), 1
        )
