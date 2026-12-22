"""Check scalar return values on a nonzero GPU lane."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase


class ReturnValueAmdGpuTestCase(AmdGpuTestCaseBase):
    def test_return_values(self):
        self.build()
        source = "return_value.hip"
        threads = self.run_to_gpu_breakpoint(source, "// INT RETURN")
        lane = next(t for t in threads if t.GetLaneID() == 2)
        self.prepare_for_gpu_step()
        self.setAsync(False)
        self.assertTrue(self.gpu_process.SetSelectedThread(lane))
        for marker, expected in [
            ("// INT RETURN", 12),
            ("// DOUBLE RETURN", 2.5),
            ("// FLOAT RETURN", 2.25),
            ("// BITINT RETURN", None),
        ]:
            if marker != "// INT RETURN":
                self.set_gpu_source_breakpoint(source, marker)
                self.runCmd("continue")
                self.assertTrue(self.gpu_process.SetSelectedThread(lane))
            self.runCmd("finish")
            self.assertEqual(lane.GetStopReason(), lldb.eStopReasonPlanComplete)
            value = lane.GetStopReturnValue()
            if expected is None:
                self.assertFalse(value.IsValid(), str(value))
            else:
                self.assertTrue(value.IsValid())
                self.assertEqual(float(value.GetValue()), expected)
