"""Load a second code object while a wave from the first is running."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase
from lldbsuite.test import lldbutil


class CodeObjectLoadWhileRunningAmdGpuTestCase(AmdGpuTestCaseBase):
    def test_breakpoint_in_code_object_loaded_while_running(self):
        self.check_load(stop_on_load=False)

    def test_stop_on_shared_library_event_while_running(self):
        self.check_load(stop_on_load=True)

    def check_load(self, stop_on_load):
        self.build()
        threads = self.run_to_gpu_breakpoint("spin.hip", "// SPIN BREAKPOINT")
        self.assertTrue(threads)

        # The host waits for spin_kernel to run past this breakpoint before
        # loading release_kernel. Its breakpoint must be in before it launches.
        listener = self.dbg.GetListener()
        self.stop_cpu_if_running(listener)
        self.gpu_target.DeleteAllBreakpoints()
        release = self.set_gpu_source_breakpoint("release.hip", "// RELEASE BREAKPOINT")
        bp = self.gpu_target.FindBreakpointByID(release)
        self.assertEqual(bp.GetNumLocations(), 0)

        if stop_on_load:
            setting = "target.process.stop-on-sharedlibrary-events"
            self.runCmd(f"settings set {setting} true")
            try:
                # The loader stop must precede the first dispatch, with the
                # pending breakpoint already resolved and spin_kernel stopped.
                self.assertFalse(self.continue_to_gpu_breakpoint(release))
                thread = self.gpu_process.GetSelectedThread()
                self.assertEqual(thread.GetStopReason(), lldb.eStopReasonDynamicLoader)
                self.assertIn(
                    "spin_kernel", thread.GetFrameAtIndex(0).GetFunctionName()
                )
                self.assertGreater(bp.GetNumResolvedLocations(), 0)
                self.assertEqual(bp.GetHitCount(), 0)
            finally:
                self.runCmd(f"settings set {setting} false")
            self.assertSuccess(self.gpu_process.Continue())
            lldbutil.expect_state_changes(
                self,
                listener,
                self.gpu_process,
                [lldb.eStateRunning, lldb.eStateStopped],
            )
            self.assertTrue(
                lldbutil.get_threads_stopped_at_breakpoint_id(self.gpu_process, release)
            )
        else:
            self.assertTrue(self.continue_to_gpu_breakpoint(release))

        self.stop_cpu_if_running(listener)
        self.gpu_target.DeleteAllBreakpoints()
        self.assertSuccess(self.gpu_process.Continue())
        self.assertSuccess(self.cpu_process.Continue())
        for process in (self.cpu_process, self.gpu_process):
            lldbutil.expect_state_changes(
                self, listener, process, [lldb.eStateRunning, lldb.eStateExited]
            )
            self.assertEqual(process.GetExitStatus(), 0)
