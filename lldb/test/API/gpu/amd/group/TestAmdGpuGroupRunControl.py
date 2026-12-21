"""Test asynchronous run control of a host process and its AMD GPU."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase
from lldbsuite.test import lldbutil


class AmdGpuGroupRunControlTestCase(AmdGpuTestCaseBase):
    def launch_with_group_stop(self):
        """Launch to GPU target creation with the plug-in's default policy."""
        self.build()
        target = lldbutil.run_to_breakpoint_make_target(self)
        launch_info = target.GetLaunchInfo()
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        process = target.Launch(launch_info, error)
        self.assertSuccess(error, "launch")
        self.assertTrue(self.gpu_target.IsValid(), "GPU target should be created")
        self.setAsync(True)
        self.expect("settings show target-group.sync-enabled", substrs=["= auto"])
        self.expect("target groups list", substrs=["synchronization on"])
        return target, process

    def expect_group_stop(self, initiator, peer):
        # Removing the initiating stop from the listener interrupts the peer.
        # Waiting for the peer first would leave the initiating stop queued.
        for member in (initiator, peer):
            lldbutil.expect_state_changes(
                self,
                self.dbg.GetListener(),
                member,
                [lldb.eStateRunning, lldb.eStateStopped],
            )

    def assert_target_sync(self, process, initiator):
        """Check that the peer stopped for the initiating target."""
        self.assertState(process.GetState(), lldb.eStateStopped)
        synced = [
            t
            for t in process.threads
            if t.GetStopReason() == lldb.eStopReasonTargetSync
        ]
        self.assertEqual(len(synced), 1, "one thread reports the group stop")
        self.assertEqual(
            synced[0].GetStopDescription(256),
            "target sync with target #%d" % self.dbg.GetIndexOfTarget(initiator),
        )

    def continue_to_exit(self, process):
        """Continuing either member should let both processes exit cleanly."""
        self.assertSuccess(process.Continue())
        for member in (self.cpu_process, self.gpu_process):
            lldbutil.expect_state_changes(
                self,
                self.dbg.GetListener(),
                member,
                [lldb.eStateRunning, lldb.eStateExited],
            )
            self.assertEqual(member.GetExitStatus(), 0)

    def test_host_breakpoint_stops_the_kernel(self):
        """A host breakpoint stops the spinning kernel for
        eStopReasonTargetSync, and continuing the host resumes both. The
        program then exits, which unloads the code object while the GPU
        process still has the threads of the kernel's waves."""
        target, process = self.launch_with_group_stop()
        gpu_process = self.gpu_process
        target.BreakpointCreateByName("host_breakpoint")

        self.assertSuccess(process.Continue())
        self.expect_group_stop(process, gpu_process)
        thread = process.GetSelectedThread()
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assert_target_sync(gpu_process, target)

        self.continue_to_exit(process)

    def test_host_breakpoint_stops_idle_gpu(self):
        """The shadow thread reports target sync after the last wave exits."""
        target, process = self.launch_with_group_stop()
        gpu_process = self.gpu_process
        bp = target.BreakpointCreateBySourceRegex(
            "HOST AFTER KERNEL", lldb.SBFileSpec("spin.hip")
        )
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertSuccess(process.Continue())
        self.expect_group_stop(process, gpu_process)
        self.assertEqual(bp.GetHitCount(), 1)
        self.assertEqual(gpu_process.GetNumThreads(), 1)
        self.assert_target_sync(gpu_process, target)
        self.continue_to_exit(process)

    def test_gpu_breakpoint_stops_the_host(self):
        """A GPU breakpoint and a subsequent lane step both stop the host."""
        _, process = self.launch_with_group_stop()
        gpu_target = self.gpu_target
        gpu_process = self.gpu_process
        bp = gpu_target.BreakpointCreateBySourceRegex(
            "GPU BREAKPOINT", lldb.SBFileSpec("spin.hip")
        )

        self.assertSuccess(gpu_process.Continue())
        self.expect_group_stop(gpu_process, process)
        threads = lldbutil.get_threads_stopped_at_breakpoint(gpu_process, bp)
        self.assertGreater(len(threads), 1)
        self.assert_target_sync(process, gpu_target)

        self.assertTrue(gpu_target.BreakpointDelete(bp.GetID()))
        thread = threads[0]
        self.assertTrue(gpu_process.SetSelectedThread(thread))
        error = lldb.SBError()
        thread.StepInstruction(False, error)
        self.assertSuccess(error)
        self.expect_group_stop(gpu_process, process)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        # Other lanes ran with the wave and lost their old breakpoint reason.
        for lane in threads[1:]:
            if lane.GetSIMD() == thread.GetSIMD():
                self.assertStopReason(lane.GetStopReason(), lldb.eStopReasonNone)
        self.assert_target_sync(process, gpu_target)
        self.continue_to_exit(gpu_process)
