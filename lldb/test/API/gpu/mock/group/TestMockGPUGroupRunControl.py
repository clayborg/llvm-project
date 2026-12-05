"""
Test group all-stop between the native process and the mock GPU: with
target.group-stop-peers on, a public stop of either process stops the other
one for eStopReasonTargetSync.
"""

import os

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil
from lldbsuite.test.tools.gpu.gpu_testcase import GpuTestCaseBase

MODE_BREAKPOINT = 0
MODE_GPU_STOPS = 1
MODE_SPIN = 2
MODE_STEP = 3
MODE_STEP_INTERRUPT = 4
MODE_GPU_DYLD_STOPS = 5
MODE_STEP_DYLD = 6
MODE_FALSE_CONDITION = 7
MODE_GPU_STOPS_BRIEFLY = 8
MODE_GPU_STOPS_DURING_CONDITIONS = 9


class TestMockGPUGroupRunControl(GpuTestCaseBase):
    NO_DEBUG_INFO_TESTCASE = True

    def set_plugin_env(self, name):
        """Set an environment variable the mock GPU plug-in reads for this
        test. lldb-server inherits it from this process."""
        os.environ[name] = "1"
        self.addTearDownHook(lambda: os.environ.pop(name, None))

    def run_to_host_breakpoint(self, mode):
        """Run to the first host_breakpoint() with g_mode set to mode. lldb
        waits for the GPU's connect stop, as it does for AMDGPU."""
        self.set_plugin_env("LLDB_MOCK_GPU_SYNCHRONOUS_CONNECT")
        self.build()
        self.runCmd("settings set target.group-stop-peers true")
        self.addTearDownHook(
            lambda: self.runCmd("settings clear target.group-stop-peers")
        )
        target, process, thread, bkpt = lldbutil.run_to_name_breakpoint(
            self, "host_breakpoint"
        )
        self.assertTrue(self.gpu_target, "the plug-in connected its GPU target")
        self.set_global(target, "g_mode", mode)
        # Continuing the host does not resume the GPU from the stop it
        # connected with, so resume it here.
        gpu_process = self.gpu_process
        self.dbg.SetAsync(True)
        self.assertSuccess(gpu_process.Continue())
        self.pull_events_until(lambda: gpu_process.GetState() == lldb.eStateRunning)
        self.dbg.SetAsync(False)
        return target, process, thread, bkpt

    def pull_events_until(self, done, timeout=10):
        """Pull events off the debugger's listener until done() is true."""
        listener = self.dbg.GetListener()
        event = lldb.SBEvent()
        while not done():
            if not listener.WaitForEvent(timeout, event):
                self.fail("timed out pulling events")

    def continue_async(self, process, gpu_process):
        """Continue the host in asynchronous mode, and pull events until both
        processes run."""
        self.dbg.SetAsync(True)
        self.addTearDownHook(lambda: self.dbg.SetAsync(False))
        self.assertSuccess(process.Continue())
        self.pull_events_until(
            lambda: process.GetState() == lldb.eStateRunning
            and gpu_process.GetState() == lldb.eStateRunning
        )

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

        process.Continue()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertState(gpu_process.GetState(), lldb.eStateStopped)
        self.assert_target_sync(process, gpu_target)
        gpu_thread = gpu_process.GetThreadAtIndex(0)
        self.assertStopReason(gpu_thread.GetStopReason(), lldb.eStopReasonException)
        self.assertEqual(gpu_thread.GetStopDescription(256), "mock GPU exception")
        self.assertEqual(self.dbg.GetSelectedTarget(), gpu_target)

    def test_asynchronous_connect_stop(self):
        """The GPU's first stop after an asynchronous connect is delivered but
        starts no group stop, so the host keeps running."""
        self.build()
        self.runCmd("settings set target.group-stop-peers true")
        self.addTearDownHook(
            lambda: self.runCmd("settings clear target.group-stop-peers")
        )
        target = self.createTestTarget()
        # Make the host spin instead of stopping at host_breakpoint().
        bkpt = target.BreakpointCreateByName("main")
        commands = lldb.SBStringList()
        commands.AppendString("expression g_mode = %d" % MODE_SPIN)
        bkpt.SetCommandLineCommands(commands)
        bkpt.SetAutoContinue(True)
        self.dbg.SetAsync(True)
        self.addTearDownHook(lambda: self.dbg.SetAsync(False))
        process = target.LaunchSimple(None, None, self.get_process_working_directory())
        self.pull_events_until(
            lambda: self.gpu_process
            and self.gpu_process.GetState() == lldb.eStateStopped
        )
        # Give a group interrupt time to land, if one was sent.
        listener = self.dbg.GetListener()
        event = lldb.SBEvent()
        while listener.WaitForEvent(1, event):
            pass
        self.assertState(process.GetState(), lldb.eStateRunning)
        process.Kill()

    def test_host_breakpoint_stops_the_gpu(self):
        """A host breakpoint stops the running GPU for eStopReasonTargetSync
        with the host target. Of several GPU threads, the one that carries the
        group's interrupt reports the target sync, and the others no reason."""
        self.set_plugin_env("LLDB_MOCK_GPU_MULTI_THREAD")
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_BREAKPOINT)
        gpu_process = self.gpu_process

        process.Continue()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assert_target_sync(gpu_process, target)
        self.assertEqual(gpu_process.GetNumThreads(), 3)
        reasons = [t.GetStopReason() for t in gpu_process.threads]
        self.assertEqual(reasons.count(lldb.eStopReasonTargetSync), 1)

    def test_interrupting_the_host_stops_the_gpu(self):
        """Interrupting the host in asynchronous mode stops the GPU too."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_SPIN)
        gpu_process = self.gpu_process

        self.continue_async(process, gpu_process)
        self.assertSuccess(process.Stop())
        self.pull_events_until(lambda: gpu_process.GetState() == lldb.eStateStopped)
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assert_target_sync(gpu_process, target)

    def test_gpu_dyld_stop_does_not_stop_the_host(self):
        """A GPU stop that the client resumes from on its own, here one for
        the dynamic loader, leaves the host running. The host stops at its
        next breakpoint, which then stops the GPU."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_GPU_DYLD_STOPS)
        gpu_process = self.gpu_process
        gpu_stop_id = gpu_process.GetStopID()

        process.Continue()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertEqual(
            thread.GetFrameAtIndex(1).GetLineEntry().GetLine(),
            line_number("main.c", "// second host breakpoint"),
        )
        self.assertState(gpu_process.GetState(), lldb.eStateStopped)
        self.assert_target_sync(gpu_process, target)
        # Two GPU stops: the dynamic loader stop, and the host's breakpoint.
        self.assertEqual(gpu_process.GetStopID() - gpu_stop_id, 2)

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

        process.Continue()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertEqual(target.FindFirstGlobalVariable("g_sum").GetValueAsSigned(), 7)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertEqual(
            thread.GetFrameAtIndex(1).GetLineEntry().GetLine(),
            line_number("main.c", "// second host breakpoint"),
        )
        self.assert_target_sync(gpu_process, target)
        # One GPU stop, for the host's second breakpoint only.
        self.assertEqual(gpu_process.GetStopID() - gpu_stop_id, 1)
