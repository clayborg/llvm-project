"""Test asynchronous run control of a host and its mock GPU."""

import os
from unittest.mock import patch

import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.gpu_testcase import GpuTestCaseBase

MODE_BREAKPOINT = 0
MODE_GPU_STOPS = 1
MODE_SPIN = 2
MODE_FALSE_CONDITION = 3


class TestMockGPUGroupRunControl(GpuTestCaseBase):
    NO_DEBUG_INFO_TESTCASE = True

    def run_to_host_breakpoint(self, mode, multi_thread=False, plugin_sync=False):
        """Enable synchronization through the plug-in or an explicit setting."""
        self.build()
        # lldb-server inherits these flags when the host launches.
        flags = {"LLDB_MOCK_GPU_SYNCHRONOUS_CONNECT": "1"}
        if multi_thread:
            flags["LLDB_MOCK_GPU_MULTI_THREAD"] = "1"
        if plugin_sync:
            flags["LLDB_MOCK_GPU_TARGET_GROUP_SYNC"] = "1"
        with patch.dict(os.environ, flags):
            target, process, thread, bkpt = lldbutil.run_to_name_breakpoint(
                self, "host_breakpoint"
            )
        self.assertTrue(self.gpu_target, "the plug-in connected its GPU target")
        if not plugin_sync:
            self.runCmd("settings set target-group.sync-enabled enabled")
        self.set_global(target, "g_mode", mode)
        self.dbg.SetAsync(True)
        self.addTearDownHook(lambda: self.dbg.SetAsync(False))
        return target, process, thread, bkpt

    def pull_events_until(self, done):
        """Pull events off the debugger's listener until done() is true."""
        listener = self.dbg.GetListener()
        event = lldb.SBEvent()
        while not done():
            if not listener.WaitForEvent(10, event):
                self.fail("timed out pulling events")

    def pull_stops(self, processes):
        """Wait for each process to report a final stop, in either order."""
        listener = self.dbg.GetListener()
        event = lldb.SBEvent()
        waiting = {process.GetUniqueID() for process in processes}
        while waiting:
            self.assertTrue(listener.WaitForEvent(30, event), "timed out pulling stops")
            state = lldb.SBProcess.GetStateFromEvent(event)
            restarted = lldb.SBProcess.GetRestartedFromEvent(event)
            if state == lldb.eStateStopped and not restarted:
                process = lldb.SBProcess.GetProcessFromEvent(event)
                waiting.discard(process.GetUniqueID())

    def continue_until_running(self, cpu, gpu):
        self.assertSuccess(cpu.Continue())
        self.pull_events_until(
            lambda: cpu.GetState() == lldb.eStateRunning
            and gpu.GetState() == lldb.eStateRunning
        )

    def continue_to_group_stop(self, process, gpu_process):
        """Continue from the host and wait for both stops."""
        self.assertSuccess(process.Continue())
        self.pull_stops([process, gpu_process])

    def set_global(self, target, name, value):
        error = lldb.SBError()
        target.FindFirstGlobalVariable(name).SetValueFromCString(str(value), error)
        self.assertSuccess(error)

    def assert_target_sync(self, process, initiator):
        """Check that the process is stopped and its first TargetSync thread
        names the expected initiator."""
        self.assertState(process.GetState(), lldb.eStateStopped)
        synced = [
            t
            for t in process.threads
            if t.GetStopReason() == lldb.eStopReasonTargetSync
        ]
        self.assertTrue(synced, "a thread stopped for the group stop")
        self.assertEqual(
            synced[0].GetStopDescription(256),
            "target sync with target #%d" % self.dbg.GetIndexOfTarget(initiator),
        )

    def test_gpu_stop_stops_the_host(self):
        """A GPU exception selects the GPU and interrupts the host."""
        target, process, _, _ = self.run_to_host_breakpoint(MODE_GPU_STOPS)
        gpu_target = self.gpu_target
        gpu_process = self.gpu_process

        self.continue_to_group_stop(process, gpu_process)
        self.assert_target_sync(process, gpu_target)
        gpu_thread = gpu_process.GetThreadAtIndex(0)
        self.assertStopReason(gpu_thread.GetStopReason(), lldb.eStopReasonException)
        self.assertEqual(gpu_thread.GetStopDescription(256), "mock GPU exception")
        self.assertEqual(self.dbg.GetSelectedTarget(), gpu_target)

    def test_host_interrupt_and_breakpoint_stop_the_gpu(self):
        """After a host halt, continuing the GPU must resume the host too."""
        target, process, thread, _ = self.run_to_host_breakpoint(
            MODE_SPIN, multi_thread=True
        )
        gpu_process = self.gpu_process

        self.continue_until_running(process, gpu_process)
        self.assertSuccess(process.Stop())
        self.pull_events_until(lambda: gpu_process.GetState() == lldb.eStateStopped)
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assert_target_sync(gpu_process, target)

        self.set_global(target, "g_spin", 0)
        gpu_stop_id = gpu_process.GetStopID()
        self.assertSuccess(gpu_process.Continue())
        self.pull_events_until(
            lambda: process.GetState() == lldb.eStateStopped
            and thread.GetStopReason() == lldb.eStopReasonBreakpoint
        )
        self.pull_events_until(lambda: gpu_process.GetState() == lldb.eStateStopped)
        self.assertEqual(gpu_process.GetStopID(), gpu_stop_id + 1)
        self.assert_target_sync(gpu_process, target)
        self.assertEqual(gpu_process.GetNumThreads(), 3)
        reasons = [t.GetStopReason() for t in gpu_process.threads]
        self.assertEqual(reasons.count(lldb.eStopReasonTargetSync), 1)

    def test_false_condition_does_not_stop_the_gpu(self):
        """A false breakpoint condition must leave the GPU running."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_FALSE_CONDITION)
        gpu_process = self.gpu_process
        false_bp = target.BreakpointCreateByName("host_conditional_breakpoint")
        # A false condition does not count as a hit, so leave a mark in g_sum
        # to show that the client evaluated it.
        false_bp.SetCondition("(g_sum = 7) == 0")
        gpu_stop_id = gpu_process.GetStopID()

        self.continue_to_group_stop(process, gpu_process)
        self.assertEqual(target.FindFirstGlobalVariable("g_sum").GetValueAsSigned(), 7)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertEqual(
            thread.GetFrameAtIndex(1).GetLineEntry().GetLine(),
            line_number("main.c", "// second host breakpoint"),
        )
        self.assert_target_sync(gpu_process, target)
        # One GPU stop, for the host's second breakpoint only.
        self.assertEqual(gpu_process.GetStopID() - gpu_stop_id, 1)

    def test_policy_belongs_to_group(self):
        """Override the GPU plug-in's preference and clear it from the CPU."""
        target, cpu, _, _ = self.run_to_host_breakpoint(
            MODE_BREAKPOINT, plugin_sync=True
        )
        gpu = self.gpu_process
        self.select_gpu()
        self.expect("target groups list", substrs=["synchronization on"])
        self.expect(
            "settings show target-group.sync-enabled",
            substrs=["target-group.sync-enabled (enum) = auto"],
        )
        self.runCmd("settings set target-group.sync-enabled disabled")
        self.runCmd("settings set target-group.stop-timeout 8")
        self.select_cpu()
        self.expect("target groups list", substrs=["synchronization off"])
        self.expect("settings show target-group.sync-enabled", substrs=["= disabled"])
        self.expect("settings show target-group.stop-timeout", substrs=["= 8"])
        self.expect(
            "settings set target-group.sync-enabled maybe",
            error=True,
            substrs=["invalid enumeration value"],
        )
        gpu_stop_id = gpu.GetStopID()
        self.assertSuccess(cpu.Continue())
        self.pull_stops([cpu])
        self.assertState(gpu.GetState(), lldb.eStateStopped)
        self.assertEqual(gpu.GetStopID(), gpu_stop_id)
        self.runCmd("settings clear target-group.sync-enabled")
        self.select_gpu()
        self.expect("settings show target-group.sync-enabled", substrs=["= auto"])
        self.expect("target groups list", substrs=["synchronization on"])
        self.continue_to_group_stop(cpu, gpu)
        self.assert_target_sync(gpu, target)

    def test_continue_waits_for_gpu_stop(self):
        """Refuse Continue until the listener delivers the GPU stop."""
        _, cpu, thread, bp = self.run_to_host_breakpoint(MODE_BREAKPOINT)
        gpu = self.gpu_process
        self.assertSuccess(cpu.Continue())
        listener = self.dbg.GetListener()
        event = lldb.SBEvent()
        while True:
            self.assertTrue(
                listener.WaitForEventForBroadcasterWithType(
                    10,
                    cpu.GetBroadcaster(),
                    lldb.SBProcess.eBroadcastBitStateChanged,
                    event,
                )
            )
            state = lldb.SBProcess.GetStateFromEvent(event)
            if (
                state == lldb.eStateStopped
                and not lldb.SBProcess.GetRestartedFromEvent(event)
            ):
                break
        self.assertEqual(bp.GetHitCount(), 2)
        # Only the CPU event has been removed. A settings change must not
        # release the CPU while the GPU stop is still in the listener queue.
        self.runCmd("settings set target-group.sync-enabled disabled")
        self.expect("settings show target-group.sync-enabled", substrs=["= disabled"])
        error = cpu.Continue()
        self.assertTrue(error.Fail())
        self.assertIn("cannot resume", error.GetCString())
        self.assertEqual(bp.GetHitCount(), 2)
        self.pull_stops([gpu])
        gpu_stop_id = gpu.GetStopID()
        self.assertSuccess(cpu.Continue())
        self.pull_stops([cpu])
        self.assertEqual(gpu.GetStopID(), gpu_stop_id)
        self.assertEqual(bp.GetHitCount(), 3)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)

    def test_step_resumes_the_gpu(self):
        """A CPU step gives the GPU a normal resume, then stops it again."""
        target, cpu, thread, _ = self.run_to_host_breakpoint(MODE_BREAKPOINT)
        gpu = self.gpu_process
        stop_id = gpu.GetStopID()
        error = lldb.SBError()
        thread.StepInstruction(False, error)
        self.assertSuccess(error)
        self.pull_stops([cpu, gpu])
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        self.assertEqual(gpu.GetStopID(), stop_id + 1)
        self.assert_target_sync(gpu, target)

    def test_async_interrupt_is_a_single_group_stop(self):
        """A repeated interrupt must not leak into the next Continue."""
        target, cpu, thread, bp = self.run_to_host_breakpoint(MODE_SPIN)
        gpu = self.gpu_process
        self.continue_until_running(cpu, gpu)
        cpu.SendAsyncInterrupt()
        gpu.SendAsyncInterrupt()
        self.pull_stops([cpu, gpu])
        self.assert_target_sync(gpu, target)
        self.set_global(target, "g_spin", 0)
        self.continue_to_group_stop(cpu, gpu)
        self.assertEqual(bp.GetHitCount(), 2)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
