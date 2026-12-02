import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase

class TestNVGPUAssert(NVGPUTestCaseBase):
    def test_gpu_asserting(self):
        """Test that we know when the GPU has asserted."""
        self.killCPUOnTeardown()

        self.build()
        source = "assert.cu"
        cpu_bp_line: int = line_number(source, "// breakpoint1")

        lldbutil.run_to_line_breakpoint(self, lldb.SBFileSpec(source), cpu_bp_line)

        self.assertEqual(self.dbg.GetNumTargets(), 2)

        self.continue_cpu_and_wait_for_gpu_to_stop()

        self.assertEqual(self.gpu_process.state, lldb.eStateStopped)

        # The asserting lane has an exception, so lldb-server sends its errorPC
        # with the stop, and `thread list` asks lldb-server about no thread.
        self.select_gpu()
        command = "thread list"
        self.assert_asks_only_about(
            command, self.packets_sent(command, "thread-list"), set()
        )
        # Look the asserting lane up by its stop reason rather than assuming it is
        # thread 0: faulting-lane selection is not guaranteed.
        thread = self.find_thread_by_stop_reason(lldb.eStopReasonException)
        self.assertIn("CUDA Exception(12): Warp Assert", str(thread))

        frame = thread.frame[0]

        # A warp assert has no errorPC. The register reads as 0, not as an
        # error, as it does for a lane of a warp without a fault.
        self.assertNotIn("CUDA Exception(12): Warp Assert at 0x", str(thread))
        errorpc = frame.FindRegister("errorpc")
        self.assertSuccess(errorpc.GetError())
        self.assertEqual(errorpc.GetValueAsUnsigned(), 0)

        # As our kernel crashes in the prologue of assert, the RA register should be the same as the PC.
        self.assertEqual(
            frame.FindRegister("RA").GetValueAsAddress(),
            frame.FindRegister("PC").GetValueAsAddress(),
        )
