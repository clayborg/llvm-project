"""Load a second code object while a wave from the first is running."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase
from lldbsuite.test import lldbutil


class CodeObjectLoadWhileRunningAmdGpuTestCase(AmdGpuTestCaseBase):
    def test_breakpoint_in_code_object_loaded_while_running(self):
        self.check_load(False)

    def test_stop_on_shared_library_event_while_running(self):
        self.check_load(True)

    def resume(self, process, stop=False):
        self.assertSuccess(process.Continue())
        states = [lldb.eStateRunning]
        if stop:
            states.append(lldb.eStateStopped)
        lldbutil.expect_state_changes(self, self.dbg.GetListener(), process, states)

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
        self.resume(self.gpu_process)
        if stop_on_load:
            setting = "target.process.stop-on-sharedlibrary-events"
            self.runCmd(f"settings set {setting} true")
            try:
                self.resume(self.cpu_process, stop=True)
                thread = self.cpu_process.GetSelectedThread()
                self.assertIn("GPU plug-in breakpoint", thread.GetStopDescription(100))
                self.assertEqual(self.gpu_process.GetState(), lldb.eStateRunning)
                self.assertGreater(bp.GetNumResolvedLocations(), 0)
                self.assertEqual(bp.GetHitCount(), 0)
            finally:
                self.runCmd(f"settings set {setting} false")

        self.resume(self.cpu_process)
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateStopped]
        )
        self.assertTrue(
            lldbutil.get_threads_stopped_at_breakpoint_id(self.gpu_process, release)
        )

        self.stop_cpu_if_running(listener)
        self.gpu_target.DeleteAllBreakpoints()
        self.assertSuccess(self.gpu_process.Continue())
        self.assertSuccess(self.cpu_process.Continue())
        for process in (self.cpu_process, self.gpu_process):
            lldbutil.expect_state_changes(
                self, listener, process, [lldb.eStateRunning, lldb.eStateExited]
            )
            self.assertEqual(process.GetExitStatus(), 0)
