"""
Test group all-stop between the native process and the mock GPU: with
target.group-synchronize-peers on, a public stop of either process stops the other
one for eStopReasonTargetSync, and resuming either resumes both.
"""

import os

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil
from lldbsuite.test.tools.gpu.gpu_testcase import GpuTestCaseBase

MODE_GPU_STOPS = 1
MODE_SPIN = 2
MODE_FALSE_CONDITION = 3


class TestMockGPUGroupRunControl(GpuTestCaseBase):
    NO_DEBUG_INFO_TESTCASE = True

    def set_plugin_env(self, name, value="1"):
        """Set an environment variable the mock GPU plug-in reads for this
        test. lldb-server inherits it from this process."""
        os.environ[name] = value
        self.addTearDownHook(lambda: os.environ.pop(name, None))

    def run_to_host_breakpoint(self, mode):
        """Run to the first host_breakpoint() with g_mode set to mode, then
        switch to asynchronous mode: a synchronous continue resumes and waits
        for the host only. lldb waits for the GPU's connect stop, as it does
        for AMDGPU."""
        self.set_plugin_env("LLDB_MOCK_GPU_SYNCHRONOUS_CONNECT")
        self.build()
        self.runCmd("settings set target.group-synchronize-peers true")
        self.addTearDownHook(
            lambda: self.runCmd("settings clear target.group-synchronize-peers")
        )
        target, process, thread, bkpt = lldbutil.run_to_name_breakpoint(
            self, "host_breakpoint"
        )
        self.assertTrue(self.gpu_target, "the plug-in connected its GPU target")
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
        """Pull events off the debugger's listener until each of processes
        has delivered a stop that was not restarted."""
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

    def continue_to_group_stop(self, process, gpu_process):
        """Continue the host, and pull events until both processes have
        stopped."""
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
        """The GPU stopping on its own stops the host for eStopReasonTargetSync
        with the GPU target, and selects the GPU target."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_GPU_STOPS)
        gpu_target = self.gpu_target
        gpu_process = self.gpu_process

        self.continue_to_group_stop(process, gpu_process)
        self.assert_target_sync(process, gpu_target)
        gpu_thread = gpu_process.GetThreadAtIndex(0)
        self.assertStopReason(gpu_thread.GetStopReason(), lldb.eStopReasonException)
        self.assertEqual(gpu_thread.GetStopDescription(256), "mock GPU exception")
        self.assertEqual(self.dbg.GetSelectedTarget(), gpu_target)

    def test_host_interrupt_and_breakpoint_stop_the_gpu(self):
        """Interrupting the host stops the GPU too. The host's stop, which
        Process::Halt's listener delivers, leaves it stopped for the user: a
        resume of the GPU resumes it too. The host's next breakpoint stops the
        GPU again. Of several GPU threads, the one that carries the group's
        interrupt reports the target sync, and the others no reason."""
        self.set_plugin_env("LLDB_MOCK_GPU_MULTI_THREAD")
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_SPIN)
        gpu_process = self.gpu_process

        self.assertSuccess(process.Continue())
        self.pull_events_until(
            lambda: process.GetState() == lldb.eStateRunning
            and gpu_process.GetState() == lldb.eStateRunning
        )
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
        """A breakpoint whose condition is false stops the host only until
        the client evaluates the condition and resumes it, which leaves the
        GPU running."""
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
