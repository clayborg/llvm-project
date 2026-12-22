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

    def test_inactive_lane_return_through_line_zero(self):
        lane = self.select_lane("// RETURN TO LINE ZERO")
        self.assertFalse(lane.IsActive())
        self.runCmd("finish")
        self.check_stop(lane, "// AFTER LINE ZERO")
        self.assertTrue(lane.IsActive())
        self.assertFalse(lane.GetStopReturnValue().IsValid())

    def test_active_lane_return_through_line_zero(self):
        lane = self.select_lane("// RETURN TO LINE ZERO", lane_id=1)
        self.runCmd("finish")
        self.check_stop(lane, "// AFTER LINE ZERO")
        self.assertEqual(lane.GetStopReturnValue().GetValueAsSigned(), 38)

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

    def test_step_over_calls_in_other_lane(self):
        lane = self.select_lane("// EVEN LANE")
        for marker in ["// SECOND BRANCH", "// EVEN AGAIN", "// STORE"]:
            self.runCmd("next")
            self.check_stop(lane, marker)
            self.assertTrue(lane.IsActive())
