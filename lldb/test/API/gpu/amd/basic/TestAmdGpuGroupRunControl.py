"""Test asynchronous run control of a host process and its AMD GPU."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase
from lldbsuite.test import lldbutil

SOURCE = "hello_world.hip"


class AmdGpuGroupRunControlTestCase(AmdGpuTestCaseBase):
    def launch_group(self):
        self.build()
        self.launch_to_gpu_target()
        self.setAsync(True)
        self.expect("settings show target-group.sync-enabled", substrs=["= auto"])
        self.expect(
            "target groups list", substrs=["synchronization on", "asynchronous"]
        )

    def expect_group_stop(self, initiator, peer):
        # Removing the initiating stop from the listener interrupts the peer.
        for member in (initiator, peer):
            lldbutil.expect_state_changes(
                self,
                self.dbg.GetListener(),
                member,
                [lldb.eStateRunning, lldb.eStateStopped],
            )
        self.assert_target_sync(peer, initiator.GetTarget())

    def continue_to_exit(self, process):
        self.assertSuccess(process.Continue())
        for member in (self.cpu_process, self.gpu_process):
            lldbutil.expect_state_changes(
                self,
                self.dbg.GetListener(),
                member,
                [lldb.eStateRunning, lldb.eStateExited],
            )
            self.assertEqual(member.GetExitStatus(), 0)

    def continue_to_host_breakpoint(self, marker):
        bp = self.cpu_target.BreakpointCreateBySourceRegex(
            marker, lldb.SBFileSpec(SOURCE)
        )
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertSuccess(self.cpu_process.Continue())
        self.expect_group_stop(self.cpu_process, self.gpu_process)
        self.assertEqual(bp.GetHitCount(), 1)
        self.assertStopReason(
            self.cpu_process.GetSelectedThread().GetStopReason(),
            lldb.eStopReasonBreakpoint,
        )

    def test_host_breakpoints_stop_running_and_idle_gpu(self):
        """The host interrupts a live wave, then the idle GPU after it exits."""
        self.launch_group()
        self.continue_to_host_breakpoint("// CPU BREAKPOINT - INTERRUPT GPU")
        self.assertGreater(self.gpu_process.GetNumThreads(), 1)

        self.continue_to_host_breakpoint("// CPU BREAKPOINT - AFTER FINISH")
        self.assertEqual(self.gpu_process.GetNumThreads(), 1)
        self.assertEqual(
            self.gpu_process.GetSelectedThread().GetName(), "AMD Native Shadow Thread"
        )
        self.continue_to_exit(self.cpu_process)

    def test_gpu_breakpoint_and_step_stop_the_host(self):
        """A GPU breakpoint and a subsequent lane step both stop the host."""
        self.launch_group()
        bp_id = self.set_gpu_source_breakpoint(SOURCE, "// GPU BREAKPOINT")
        gpu = self.gpu_process
        self.assertSuccess(gpu.Continue())
        self.expect_group_stop(gpu, self.cpu_process)
        threads = lldbutil.get_threads_stopped_at_breakpoint_id(gpu, bp_id)
        self.assertGreater(len(threads), 1)
        self.assertTrue(self.gpu_target.BreakpointDelete(bp_id))

        thread = threads[0]
        self.assertTrue(gpu.SetSelectedThread(thread))
        error = lldb.SBError()
        thread.StepInstruction(False, error)
        self.assertSuccess(error)
        self.expect_group_stop(gpu, self.cpu_process)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        # Other lanes ran with the wave and lost their old breakpoint reason.
        for lane in threads[1:]:
            if lane.GetSIMD() == thread.GetSIMD():
                self.assertStopReason(lane.GetStopReason(), lldb.eStopReasonNone)
        self.continue_to_exit(gpu)
