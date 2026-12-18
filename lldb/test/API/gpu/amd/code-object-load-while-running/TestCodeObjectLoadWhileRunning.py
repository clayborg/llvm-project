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

    def resume(self, process, stop=False):
        self.assertSuccess(process.Continue())
        states = [lldb.eStateRunning]
        if stop:
            states.append(lldb.eStateStopped)
        lldbutil.expect_state_changes(self, self.dbg.GetListener(), process, states)

    def run_host_to_load(self):
        setting = "target.process.stop-on-sharedlibrary-events"
        self.runCmd(f"settings set {setting} true")
        try:
            self.resume(self.cpu_process, stop=True)
            thread = self.cpu_process.GetSelectedThread()
            self.assertIn("GPU plug-in breakpoint", thread.GetStopDescription(100))
        finally:
            self.runCmd(f"settings set {setting} false")

    def set_release_breakpoint(self):
        return self.set_gpu_source_breakpoint("release.hip", "// RELEASE BREAKPOINT")

    def test_breakpoint_in_code_object_loaded_while_running(self):
        self.run_to_spin()
        release = self.set_release_breakpoint()
        self.assertEqual(
            self.gpu_target.FindBreakpointByID(release).GetNumLocations(), 0
        )
        self.resume(self.gpu_process)
        self.continue_to_release(release)

    def test_stop_on_shared_library_event_while_running(self):
        self.run_to_spin()
        release = self.set_release_breakpoint()
        bp = self.gpu_target.FindBreakpointByID(release)
        self.assertEqual(bp.GetNumLocations(), 0)
        self.resume(self.gpu_process)
        self.run_host_to_load()
        self.assertEqual(self.gpu_process.GetState(), lldb.eStateRunning)
        self.assertGreater(bp.GetNumResolvedLocations(), 0)
        self.assertEqual(bp.GetHitCount(), 0)
        self.continue_to_release(release)

    def test_load_without_pending_breakpoints(self):
        self.run_to_spin()
        self.resume(self.gpu_process)
        stop_id = self.gpu_process.GetStopID()
        self.run_host_to_load()
        self.assertEqual(self.gpu_process.GetState(), lldb.eStateRunning)
        self.assertEqual(self.gpu_process.GetStopID(), stop_id)
        # The host is still at the loader, so the first launch must hit.
        self.continue_to_release(self.set_release_breakpoint())

    def test_gpu_breakpoint_during_loader_stop(self):
        self.run_to_spin()
        frame = self.gpu_process.GetSelectedThread().GetFrameAtIndex(0)
        flag = frame.FindVariable("flag").GetValueAsUnsigned()
        self.assertNotEqual(flag, 0)
        end = self.set_gpu_source_breakpoint("spin.hip", "// SPIN END")
        self.resume(self.gpu_process)
        self.run_host_to_load()

        # Release the spinning wave through the mapped host flag while the
        # loader update is still pending. Only the notifier can see this stop.
        error = lldb.SBError()
        written = self.cpu_process.WriteMemory(flag, b"\x02\x00\x00\x00", error)
        self.assertSuccess(error)
        self.assertEqual(written, 4)
        lldbutil.expect_state_changes(
            self, self.dbg.GetListener(), self.gpu_process, [lldb.eStateStopped]
        )
        self.assertTrue(
            lldbutil.get_threads_stopped_at_breakpoint_id(self.gpu_process, end)
        )
        self.assertEqual(self.cpu_process.GetState(), lldb.eStateStopped)
        self.continue_to_exit()

    def test_load_preserves_stopped_gpu(self):
        self.build()
        target = self.createTestTarget()
        host = target.LaunchSimple(None, None, self.get_process_working_directory())
        self.assertTrue(host.IsValid())
        # Keep the initial GPU stop while the host loads spin_kernel.
        self.assertEqual(self.gpu_process.GetState(), lldb.eStateStopped)
        stop_id = self.gpu_process.GetStopID()
        first = self.set_gpu_source_breakpoint("spin.hip", "// SPIN BREAKPOINT")
        bp = self.gpu_target.FindBreakpointByID(first)
        self.assertEqual(bp.GetNumLocations(), 0)
        self.setAsync(True)
        self.run_host_to_load()
        self.assertEqual(self.gpu_process.GetState(), lldb.eStateStopped)
        self.assertEqual(self.gpu_process.GetStopID(), stop_id)
        self.assertGreater(bp.GetNumResolvedLocations(), 0)
        self.assertEqual(bp.GetHitCount(), 0)
        self.assertTrue(self.continue_to_gpu_breakpoint(first))
        self.continue_to_exit()

    def continue_to_release(self, release):
        listener = self.dbg.GetListener()
        self.resume(self.cpu_process)
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateStopped]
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
