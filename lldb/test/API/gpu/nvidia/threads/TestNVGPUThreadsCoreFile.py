"""A core file of threads.cu stops the same threads with the kernel's fault as
the live session that TestNVGPUThreads checks."""

import lldb
from lldbsuite.test.tools.gpu.nvgpu_core_testcase import NVGPUCoreTestCaseBase


class TestNVGPUThreadsCoreFile(NVGPUCoreTestCaseBase):
    def test_exception_stops_only_the_active_lanes(self):
        """Only thread 5 runs the faulting load; the other 31 threads of its
        warp wait at the next barrier. The core records the warp's exception
        in the row of every lane of the warp, but only the lane that the warp
        marks active is stopped by it and selected, as in a live session. The
        warp's other lanes read its errorPC and have no stop reason."""
        _, process = self.generate_and_load_core()

        threads = {self.thread_coords(thread)[1][0]: thread for thread in process}
        faulting = [
            x
            for x, thread in threads.items()
            if thread.GetStopReason() == lldb.eStopReasonException
        ]
        self.assertEqual(faulting, [5])
        selected = process.GetSelectedThread()
        self.assertEqual(self.thread_coords(selected), ((0, 0, 0), (5, 0, 0)))
        self.assertIn("Warp Misaligned Address", selected.GetStopDescription(256))
        fault_pc = self.read_register(selected.frame[0], "errorPC")
        self.assertNotEqual(fault_pc, 0)

        same_warp = threads[4]
        self.assertFalse(same_warp.IsActive())
        self.assertEqual(same_warp.GetStopReason(), lldb.eStopReasonNone)
        self.assertEqual(self.read_register(same_warp.frame[0], "errorPC"), fault_pc)

        other_warp = threads[511]
        self.assertEqual(other_warp.GetStopReason(), lldb.eStopReasonNone)
        self.assertEqual(self.read_register(other_warp.frame[0], "errorPC"), 0)
