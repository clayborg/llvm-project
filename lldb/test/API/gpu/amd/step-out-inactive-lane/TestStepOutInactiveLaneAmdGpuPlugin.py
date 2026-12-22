"""Stepping across calls executed by another lane in the same wave."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase
from lldbsuite.test.lldbtest import line_number

SOURCE = "step_out.hip"


class StepOutInactiveLaneAmdGpuTestCase(AmdGpuTestCaseBase):
    def select_lane(self, marker, lane_id=0):
        self.build()
        self.run_to_gpu_breakpoint(SOURCE, marker)
        self.prepare_for_gpu_step()
        self.gpu_target.DeleteAllBreakpoints()
        self.setAsync(False)
        lane = next(t for t in self.gpu_process if t.GetLaneID() == lane_id)
        self.assertTrue(self.gpu_process.SetSelectedThread(lane))
        return lane

    def check_stop(self, lane, marker):
        self.assertEqual(lane.GetStopReason(), lldb.eStopReasonPlanComplete)
        self.assertEqual(
            lane.GetFrameAtIndex(0).GetLineEntry().GetLine(),
            line_number(SOURCE, marker),
        )

    def test_step_out_inactive_lane(self):
        lane = self.select_lane("// ODD LANE BREAKPOINT")
        self.assertFalse(lane.IsActive())
        self.runCmd("finish")
        self.check_stop(lane, "// ODD LANE CALL")
        self.assertFalse(lane.IsActive())
        self.assertFalse(lane.GetStopReturnValue().IsValid())

        self.runCmd("next")
        self.check_stop(lane, "// SECOND BRANCH")
        self.assertTrue(lane.IsActive())

    def test_user_breakpoints_at_return_address(self):
        inactive = self.select_lane("// ODD LANE BREAKPOINT")
        active = next(t for t in self.gpu_process if t.GetLaneID() == 1)
        return_pc = inactive.GetFrameAtIndex(1).GetPC()
        inactive_bp = self.gpu_target.BreakpointCreateByAddress(return_pc)
        inactive_bp.SetThreadID(inactive.GetThreadID())
        active_bp = self.gpu_target.BreakpointCreateByAddress(return_pc)
        active_bp.SetThreadID(active.GetThreadID())

        self.runCmd("finish")
        self.check_stop(inactive, "// ODD LANE CALL")
        for bp, count in [(inactive_bp, 0), (active_bp, 1)]:
            self.assertEqual(bp.GetHitCount(), count)
            self.assertEqual(bp.GetLocationAtIndex(0).GetHitCount(), count)

    def test_step_over_calls_in_other_lane(self):
        lane = self.select_lane("// EVEN LANE")
        for marker in ["// SECOND BRANCH", "// EVEN AGAIN", "// STORE"]:
            self.runCmd("next")
            self.check_stop(lane, marker)
            self.assertTrue(lane.IsActive())
