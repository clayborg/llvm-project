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

    def test_step_over_calls_in_other_lane(self):
        lane = self.select_lane("// EVEN LANE")
        for marker in ["// SECOND BRANCH", "// EVEN AGAIN", "// STORE"]:
            self.runCmd("next")
            self.check_stop(lane, marker)
            self.assertTrue(lane.IsActive())

    def test_until_returns_inactive_lane(self):
        marker = "// ODD LANE BREAKPOINT"
        lane = self.select_lane(marker)
        self.assertFalse(lane.IsActive())
        self.runCmd(f"thread until {line_number(SOURCE, marker)}")
        self.check_stop(lane, "// ODD LANE CALL")
        self.assertFalse(lane.IsActive())

    def test_until_returns_to_recursive_caller(self):
        marker = "// RECURSIVE BREAKPOINT"
        lane = self.select_lane(marker)
        self.assertFalse(lane.IsActive())
        caller_cfa = lane.GetFrameAtIndex(1).GetCFA()
        depth = lane.GetNumFrames()
        self.runCmd(f"thread until {line_number(SOURCE, marker)}")
        self.check_stop(lane, "// RECURSIVE CALL")
        self.assertEqual(lane.GetNumFrames(), depth - 1)
        self.assertEqual(lane.GetFrameAtIndex(0).GetCFA(), caller_cfa)

    def test_until_in_kernel(self):
        lane = self.select_lane("// EVEN LANE")
        self.runCmd(f"thread until {line_number(SOURCE, '// STORE')}")
        self.check_stop(lane, "// STORE")
        # This line cannot execute again. Stop before losing the wave.
        self.runCmd(f"thread until {line_number(SOURCE, '// EVEN LANE')}")
        self.assertEqual(lane.GetStopReason(), lldb.eStopReasonPlanComplete)
        pc = lane.GetFrameAtIndex(0).GetPCAddress()
        inst = self.gpu_target.ReadInstructions(pc, 1).GetInstructionAtIndex(0)
        self.assertEqual(inst.GetMnemonic(self.gpu_target), "s_endpgm")

    def test_step_over_physical_path(self):
        lane = self.select_lane("// EVEN LANE")
        setting = "plugin.process.amdgpu.lane-divergence-support"
        self.expect(f"settings show {setting}", substrs=["= true"])
        self.runCmd(f"settings set {setting} false")
        self.runCmd("next")
        self.check_stop(lane, "// ODD LANE CALL")
        self.assertFalse(lane.IsActive())
        self.runCmd(f"settings clear {setting}")
        self.expect(f"settings show {setting}", substrs=["= true"])
