"""Load a second code object while a wave from the first is running."""

from amdgpu_testcase import AmdGpuTestCaseBase


class CodeObjectLoadWhileRunningAmdGpuTestCase(AmdGpuTestCaseBase):
    def test_breakpoint_in_code_object_loaded_while_running(self):
        self.build()
        threads = self.run_to_gpu_breakpoint("spin.hip", "// SPIN BREAKPOINT")
        self.assertTrue(threads)

        # The host waits for spin_kernel to run past this breakpoint before
        # loading release_kernel. Its breakpoint must be in before it launches.
        self.stop_cpu_if_running(self.dbg.GetListener())
        self.gpu_target.DeleteAllBreakpoints()
        release_bp_id = self.set_gpu_source_breakpoint(
            "release.hip", "// RELEASE BREAKPOINT"
        )
        release_bp = self.gpu_target.FindBreakpointByID(release_bp_id)
        self.assertEqual(release_bp.GetNumLocations(), 0)
        self.assertTrue(self.continue_to_gpu_breakpoint(release_bp_id))

        self.continue_gpu_to_exit()
