"""Load a second code object while a wave from the first is running."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase
from lldbsuite.test import lldbutil


class CodeObjectLoadWhileRunningAmdGpuTestCase(AmdGpuTestCaseBase):
    def test_breakpoint_in_code_object_loaded_while_running(self):
        self.build()
        threads = self.run_to_gpu_breakpoint("spin.hip", "// SPIN BREAKPOINT")
        self.assertTrue(threads)

        # The host waits for spin_kernel to run past this breakpoint before
        # loading release_kernel. Its breakpoint must be in before it launches.
        listener = self.dbg.GetListener()
        self.stop_cpu_if_running(listener)
        self.gpu_target.DeleteAllBreakpoints()
        release_bp_id = self.set_gpu_source_breakpoint(
            "release.hip", "// RELEASE BREAKPOINT"
        )
        release_bp = self.gpu_target.FindBreakpointByID(release_bp_id)
        self.assertEqual(release_bp.GetNumLocations(), 0)
        self.assertTrue(self.continue_to_gpu_breakpoint(release_bp_id))

        self.stop_cpu_if_running(listener)
        self.gpu_target.DeleteAllBreakpoints()
        self.assertSuccess(self.gpu_process.Continue())
        self.assertSuccess(self.cpu_process.Continue())
        for process in (self.cpu_process, self.gpu_process):
            lldbutil.expect_state_changes(
                self, listener, process, [lldb.eStateRunning, lldb.eStateExited]
            )
            self.assertEqual(process.GetExitStatus(), 0)
