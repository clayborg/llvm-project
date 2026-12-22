"""Step out through nested inline frames on a multi-lane wave."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase


class InlineStepOutAmdGpuTestCase(AmdGpuTestCaseBase):
    def check_inline_step_out(self, opt):
        self.build(dictionary={"CFLAGS_EXTRAS": opt})
        threads = self.run_to_gpu_breakpoint("inline.hip", "// INLINE BREAKPOINT")
        self.assertEqual(len(threads), 2)
        self.prepare_for_gpu_step()
        self.gpu_target.DeleteAllBreakpoints()
        self.setAsync(False)
        sibling, lane = threads
        self.assertTrue(self.gpu_process.SetSelectedThread(lane))
        self.assertTrue(lane.GetFrameAtIndex(0).IsInlined())
        for caller in ["accum(", "kernel("]:
            self.runCmd("finish")
            self.assertEqual(lane.GetStopReason(), lldb.eStopReasonPlanComplete)
            self.assertTrue(
                lane.GetFrameAtIndex(0).GetFunctionName().startswith(caller)
            )
            self.assertEqual(sibling.GetStopReason(), lldb.eStopReasonNone)

    def test_inline_step_out(self):
        self.check_inline_step_out("-O0")

    def test_optimized_inline_step_out(self):
        self.check_inline_step_out("-O3")
