"""Load a second code object while a wave from the first is running."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase
from lldbsuite.test import lldbutil


class CodeObjectLoadWhileRunningAmdGpuTestCase(AmdGpuTestCaseBase):
    def run_to_spin(self):
        self.build()
        self.assertTrue(self.run_to_gpu_breakpoint("spin.hip", "// SPIN BREAKPOINT"))
        self.stop_cpu_if_running(self.dbg.GetListener())
        self.gpu_target.DeleteAllBreakpoints()

    def set_release_breakpoint(self):
        return self.set_gpu_source_breakpoint("release.hip", "// RELEASE BREAKPOINT")

    def resume(self, process, stop=False):
        self.assertSuccess(process.Continue())
        states = [lldb.eStateRunning]
        if stop:
            states.append(lldb.eStateStopped)
        lldbutil.expect_state_changes(self, self.dbg.GetListener(), process, states)

    def test_breakpoint_in_code_object_loaded_while_running(self):
        self.run_to_spin()
        release = self.set_release_breakpoint()
        self.assertEqual(
            self.gpu_target.FindBreakpointByID(release).GetNumLocations(), 0
        )
        self.assertTrue(self.continue_to_gpu_breakpoint(release))
        self.continue_to_exit()

    def test_stop_on_shared_library_event_while_running(self):
        self.run_to_spin()
        release = self.set_release_breakpoint()
        bp = self.gpu_target.FindBreakpointByID(release)
        self.assertEqual(bp.GetNumLocations(), 0)
        setting = "target.process.stop-on-sharedlibrary-events"
        self.runCmd(f"settings set {setting} true")
        try:
            self.resume(self.gpu_process)
            self.resume(self.cpu_process, stop=True)
            thread = self.cpu_process.GetSelectedThread()
            self.assertEqual(thread.GetStopReason(), lldb.eStopReasonDynamicLoader)
            self.assertEqual(self.gpu_process.GetState(), lldb.eStateRunning)
            self.assertGreater(bp.GetNumResolvedLocations(), 0)
            self.assertEqual(bp.GetHitCount(), 0)
        finally:
            self.runCmd(f"settings set {setting} false")
        self.continue_to_release(release)

    def test_failed_breakpoint_keeps_host_stopped(self):
        self.run_to_spin()
        # AMDGPU cannot install hardware breakpoints. Force a failure when
        # the new module resolves this pending breakpoint.
        self.select_gpu()
        self.runCmd("settings set target.require-hardware-breakpoint true")
        try:
            release = self.set_release_breakpoint()
        finally:
            self.runCmd("settings set target.require-hardware-breakpoint false")
        self.resume(self.gpu_process)
        self.resume(self.cpu_process, stop=True)
        error = self.cpu_process.Continue()
        self.assertTrue(error.Fail())
        self.assertIn("Failed to install GPU breakpoint", error.GetCString())
        self.assertTrue(self.gpu_target.BreakpointDelete(release))
        self.continue_to_release(self.set_release_breakpoint())

    def continue_to_release(self, release):
        self.resume(self.cpu_process)
        lldbutil.expect_state_changes(
            self, self.dbg.GetListener(), self.gpu_process, [lldb.eStateStopped]
        )
        self.assertTrue(
            lldbutil.get_threads_stopped_at_breakpoint_id(self.gpu_process, release)
        )
        self.continue_to_exit()

    def continue_to_exit(self):
        listener = self.dbg.GetListener()
        self.stop_cpu_if_running(listener)
        self.gpu_target.DeleteAllBreakpoints()
        self.assertSuccess(self.gpu_process.Continue())
        self.assertSuccess(self.cpu_process.Continue())
        for process in (self.cpu_process, self.gpu_process):
            lldbutil.expect_state_changes(
                self, listener, process, [lldb.eStateRunning, lldb.eStateExited]
            )
            self.assertEqual(process.GetExitStatus(), 0)
