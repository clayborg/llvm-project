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
        self.assertTrue(self.run_to_gpu_breakpoint("spin.hip", "// SPIN BREAKPOINT"))
        listener = self.dbg.GetListener()
        self.stop_cpu_if_running(listener)
        self.gpu_target.DeleteAllBreakpoints()

        # The host loads release_kernel only after spin_kernel resumes.
        release = self.set_gpu_source_breakpoint("release.hip", "// RELEASE BREAKPOINT")
        bp = self.gpu_target.FindBreakpointByID(release)
        self.assertEqual(bp.GetNumLocations(), 0)
        self.assertSuccess(self.gpu_process.Continue())
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning]
        )

        if stop_on_load:
            setting = "target.process.stop-on-sharedlibrary-events"
            self.runCmd(f"settings set {setting} true")
            try:
                self.assertSuccess(self.cpu_process.Continue())
                lldbutil.expect_state_changes(
                    self,
                    listener,
                    self.cpu_process,
                    [lldb.eStateRunning, lldb.eStateStopped],
                )
                thread = self.cpu_process.GetSelectedThread()
                self.assertIn("GPU plug-in breakpoint", thread.GetStopDescription(100))
                self.assertEqual(self.gpu_process.GetState(), lldb.eStateRunning)
                self.assertGreater(bp.GetNumResolvedLocations(), 0)
                self.assertEqual(bp.GetHitCount(), 0)
            finally:
                self.runCmd(f"settings set {setting} false")

        self.assertSuccess(self.cpu_process.Continue())
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateRunning]
        )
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
