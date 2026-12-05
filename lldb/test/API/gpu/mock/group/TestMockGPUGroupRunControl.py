"""
Test group all-stop between the native process and the mock GPU: with
target.group-stop-peers on, a public stop of either process stops the other
one for eStopReasonTargetSync, and resuming either resumes both.
"""

import os
import time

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
MODE_PLUGIN_HALTS = 10


class TestMockGPUGroupRunControl(GpuTestCaseBase):
    NO_DEBUG_INFO_TESTCASE = True

    def run_to_host_breakpoint(self, mode, group_stop_peers=True):
        """Run to the first host_breakpoint() with g_mode set to mode."""
        self.build()
        self.runCmd(
            "settings set target.group-stop-peers %s"
            % ("true" if group_stop_peers else "false")
        )
        self.addTearDownHook(
            lambda: self.runCmd("settings clear target.group-stop-peers")
        )
        target, process, thread, bkpt = lldbutil.run_to_name_breakpoint(
            self, "host_breakpoint"
        )
        self.assertTrue(self.gpu_target, "the plug-in connected its GPU target")
        # The GPU stops when it connects. Nothing pulls its events off the
        # debugger's listener in a script, as the command line's event loop
        # does, so pull them here, or the GPU never counts as stopped.
        gpu_process = self.gpu_process
        self.pull_events_until(lambda: gpu_process.GetState() == lldb.eStateStopped)
        self.set_global(target, "g_mode", mode)
        return target, process, thread, bkpt

    def pull_events_until(self, done, timeout=10):
        """Pull events off the debugger's listener until done() is true."""
        listener = self.dbg.GetListener()
        event = lldb.SBEvent()
        while not done():
            if not listener.WaitForEvent(timeout, event):
                self.fail("timed out pulling events")

    def relaunch(self, target, mode):
        """Kill the host and run it again to host_breakpoint() with g_mode set
        to mode. Returns the new host and GPU processes."""
        self.dbg.SetSelectedTarget(target)
        self.runCmd("process kill")
        self.runCmd("run")
        # The new run's GPU target is the newest target.
        gpu_target = self.dbg.GetTargetAtIndex(self.dbg.GetNumTargets() - 1)
        gpu_process = gpu_target.GetProcess()
        self.pull_events_until(lambda: gpu_process.GetState() == lldb.eStateStopped)
        self.set_global(target, "g_mode", mode)
        return target.GetProcess(), gpu_process

    def pull_stops(self, processes, timeout=30):
        """Pull events off the debugger's listener until each of processes
        has delivered a stop that was not restarted."""
        listener = self.dbg.GetListener()
        event = lldb.SBEvent()
        waiting = {process.GetUniqueID() for process in processes}
        while waiting:
            self.assertTrue(
                listener.WaitForEvent(timeout, event), "timed out pulling stops"
            )
            state = lldb.SBProcess.GetStateFromEvent(event)
            restarted = lldb.SBProcess.GetRestartedFromEvent(event)
            if state == lldb.eStateStopped and not restarted:
                process = lldb.SBProcess.GetProcessFromEvent(event)
                waiting.discard(process.GetUniqueID())

    def set_global(self, target, name, value):
        error = lldb.SBError()
        target.FindFirstGlobalVariable(name).SetValueFromCString(str(value), error)
        self.assertSuccess(error)

    def target_index(self, target):
        return self.dbg.GetIndexOfTarget(target)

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
            "target sync with target #%d" % self.target_index(initiator),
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

    def test_continue_resumes_the_gpu_from_its_connect_stop(self):
        """Continuing the host resumes the GPU from the stop it connected with,
        also when lldb waited for that stop synchronously."""
        os.environ["LLDB_MOCK_GPU_SYNCHRONOUS_CONNECT"] = "1"
        self.addTearDownHook(
            lambda: os.environ.pop("LLDB_MOCK_GPU_SYNCHRONOUS_CONNECT", None)
        )
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_GPU_STOPS)

        process.Continue()
        gpu_thread = self.gpu_process.GetThreadAtIndex(0)
        self.assertEqual(gpu_thread.GetStopDescription(256), "mock GPU exception")
        self.assert_target_sync(process, self.gpu_target)

    def test_relaunch_during_group_stop(self):
        """Running the host again while a group stop is on starts the new run
        without it, so a host breakpoint stops the new GPU."""
        os.environ["LLDB_MOCK_GPU_SYNCHRONOUS_CONNECT"] = "1"
        self.addTearDownHook(
            lambda: os.environ.pop("LLDB_MOCK_GPU_SYNCHRONOUS_CONNECT", None)
        )
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_BREAKPOINT)
        process.Continue()
        self.assert_target_sync(self.gpu_process, target)

        process, gpu_process = self.relaunch(target, MODE_BREAKPOINT)
        process.Continue()
        self.assert_target_sync(gpu_process, target)

    def test_setting_changes_take_effect_on_the_next_run(self):
        """Changing target.group-stop-peers while the GPU is connected leaves
        the current run as it started, in both directions."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_BREAKPOINT)
        # The setting is the host target's, so set it with the host selected.
        self.dbg.SetSelectedTarget(target)
        self.runCmd("settings set target.group-stop-peers false")
        process.Continue()
        self.assert_target_sync(self.gpu_process, target)

        process, gpu_process = self.relaunch(target, MODE_BREAKPOINT)
        self.dbg.SetSelectedTarget(target)
        self.runCmd("settings set target.group-stop-peers true")
        process.Continue()
        # Off for this run: the host's resume left the GPU stopped.
        self.assertState(gpu_process.GetState(), lldb.eStateStopped)
        self.assertStopReason(
            gpu_process.GetThreadAtIndex(0).GetStopReason(), lldb.eStopReasonTrace
        )

        process, gpu_process = self.relaunch(target, MODE_BREAKPOINT)
        process.Continue()
        self.assert_target_sync(gpu_process, target)

    def test_host_breakpoint_stops_the_gpu(self):
        """A host breakpoint stops the running GPU for eStopReasonTargetSync
        with the host target."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_BREAKPOINT)
        gpu_process = self.gpu_process

        process.Continue()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertState(gpu_process.GetState(), lldb.eStateStopped)
        self.assert_target_sync(gpu_process, target)

    def test_one_thread_reports_target_sync(self):
        """With several GPU threads, the one that carries the group's
        interrupt reports the target sync, and the others no reason."""
        os.environ["LLDB_MOCK_GPU_MULTI_THREAD"] = "1"
        self.addTearDownHook(lambda: os.environ.pop("LLDB_MOCK_GPU_MULTI_THREAD", None))
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_BREAKPOINT)
        gpu_process = self.gpu_process

        process.Continue()
        self.assert_target_sync(gpu_process, target)
        self.assertEqual(gpu_process.GetNumThreads(), 3)
        reasons = [t.GetStopReason() for t in gpu_process.threads]
        self.assertEqual(reasons.count(lldb.eStopReasonTargetSync), 1)

    def test_resuming_the_gpu_resumes_the_host(self):
        """Continuing the GPU process after a group stop resumes the host as
        well, which runs to its next breakpoint."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_GPU_STOPS)
        gpu_process = self.gpu_process
        process.Continue()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertState(gpu_process.GetState(), lldb.eStateStopped)

        self.set_global(target, "g_spin", 0)
        gpu_process.Continue()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertEqual(
            thread.GetFrameAtIndex(1).GetLineEntry().GetLine(),
            line_number("main.c", "// second host breakpoint"),
        )

    def test_interrupting_the_host_stops_the_gpu(self):
        """Interrupting the host in asynchronous mode stops the GPU too."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_SPIN)
        gpu_process = self.gpu_process

        self.dbg.SetAsync(True)
        self.addTearDownHook(lambda: self.dbg.SetAsync(False))
        self.assertSuccess(process.Continue())
        self.pull_events_until(
            lambda: process.GetState() == lldb.eStateRunning
            and gpu_process.GetState() == lldb.eStateRunning
        )
        self.assertSuccess(process.Stop())
        self.pull_events_until(lambda: gpu_process.GetState() == lldb.eStateStopped)
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assert_target_sync(gpu_process, target)

    def fail_first_gpu_resume(self):
        os.environ["LLDB_MOCK_GPU_FAIL_RESUME"] = "1"
        self.addTearDownHook(lambda: os.environ.pop("LLDB_MOCK_GPU_FAIL_RESUME", None))

    def test_peer_fails_to_resume(self):
        """When the GPU fails to resume with the group, the host still runs,
        and its next stop does not wait for the GPU, which lldb sees exit."""
        self.fail_first_gpu_resume()
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_BREAKPOINT)
        gpu_process = self.gpu_process

        self.assertSuccess(process.Continue())
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertState(gpu_process.GetState(), lldb.eStateExited)
        self.assertSuccess(process.Continue())
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)

    def test_initiator_fails_to_resume(self):
        """Continuing the GPU resumes the host once the GPU's resume is sent,
        so the host runs on when the GPU then fails to resume."""
        self.fail_first_gpu_resume()
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_BREAKPOINT)
        gpu_process = self.gpu_process

        self.assertSuccess(gpu_process.Continue())
        self.pull_events_until(lambda: process.GetState() == lldb.eStateStopped)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertState(gpu_process.GetState(), lldb.eStateExited)

    def test_continue_before_halt_stop_is_pulled(self):
        """Continuing the host right after halting it, before the halt's stop
        event is pulled, leaves no group stop behind: a later GPU stop still
        stops the host."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_SPIN)
        gpu_process = self.gpu_process

        self.dbg.SetAsync(True)
        self.addTearDownHook(lambda: self.dbg.SetAsync(False))
        self.assertSuccess(process.Continue())
        self.pull_events_until(
            lambda: process.GetState() == lldb.eStateRunning
            and gpu_process.GetState() == lldb.eStateRunning
        )
        self.assertSuccess(process.Stop())
        self.assertSuccess(process.Continue())
        self.pull_events_until(
            lambda: process.GetState() == lldb.eStateRunning
            and gpu_process.GetState() == lldb.eStateRunning
        )

        self.assertSuccess(gpu_process.Stop())
        self.pull_events_until(lambda: process.GetState() == lldb.eStateStopped)
        self.assert_target_sync(process, self.gpu_target)

    def test_gpu_stop_during_host_step(self):
        """The GPU stopping while the host steps over a line stops the host
        for eStopReasonTargetSync, at whichever of the step's internal stops
        the group stop lands on, and keeps the step: continuing finishes it."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_STEP)
        gpu_target = self.gpu_target
        gpu_process = self.gpu_process
        step_line = line_number("main.c", "// step over this line")
        after_line = line_number("main.c", "// after the step")
        step_bp = target.BreakpointCreateByLocation("main.c", step_line)
        process.Continue()
        target.BreakpointDelete(step_bp.GetID())
        self.assertEqual(thread.GetFrameAtIndex(0).GetLineEntry().GetLine(), step_line)

        thread.StepOver()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertState(gpu_process.GetState(), lldb.eStateStopped)
        self.assertEqual(
            thread.GetStopReason(),
            lldb.eStopReasonTargetSync,
            "host stop: %s" % thread.GetStopDescription(256),
        )
        self.assertEqual(
            thread.GetStopDescription(256),
            "target sync with target #%d" % self.target_index(gpu_target),
        )
        gpu_thread = gpu_process.GetThreadAtIndex(0)
        self.assertEqual(gpu_thread.GetStopDescription(256), "mock GPU exception")

        process.Continue()
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        self.assertEqual(thread.GetFrameAtIndex(0).GetLineEntry().GetLine(), after_line)

    def test_gpu_interrupt_during_host_step(self):
        """Interrupting the GPU early, midway and late in a host step over a
        line that takes many internal stops (single steps and run-to
        breakpoints) stops the host for eStopReasonTargetSync and keeps the
        step."""
        descriptions = []
        for delay in (0.1, 0.7, 1.8):
            target, process, thread, _ = self.run_to_host_breakpoint(
                MODE_STEP_INTERRUPT
            )
            gpu_process = self.gpu_process
            step_line = line_number("main.c", "// interrupt this step")
            step_bp = target.BreakpointCreateByLocation("main.c", step_line)
            process.Continue()
            target.BreakpointDelete(step_bp.GetID())
            self.assertEqual(
                thread.GetFrameAtIndex(0).GetLineEntry().GetLine(), step_line
            )

            self.dbg.SetAsync(True)
            thread.StepOver()
            self.pull_events_until(
                lambda: process.GetState() == lldb.eStateRunning
                and gpu_process.GetState() == lldb.eStateRunning
            )
            time.sleep(delay)
            self.assertSuccess(gpu_process.Stop())
            self.pull_events_until(lambda: process.GetState() == lldb.eStateStopped)
            self.dbg.SetAsync(False)
            descriptions.append(
                (
                    thread.GetStopReason(),
                    thread.GetStopDescription(256),
                    thread.GetFrameAtIndex(0).GetLineEntry().GetLine(),
                )
            )
            process.Kill()
            self.dbg.DeleteTarget(self.gpu_target)
            self.dbg.DeleteTarget(target)
        for reason, description, line in descriptions:
            self.assertEqual(
                reason,
                lldb.eStopReasonTargetSync,
                "host stops: %s" % descriptions,
            )
            self.assertEqual(line, step_line, "host stops: %s" % descriptions)

    def continue_gpu_before_host_stop_is_delivered(self, delay):
        """Continue the GPU delay seconds after its stop, without pulling the
        host's group interrupt stop. That stop alone is restarted: the host's
        next breakpoint is still reported."""
        target, process, thread, bkpt = self.run_to_host_breakpoint(
            MODE_GPU_STOPS_BRIEFLY
        )
        gpu_process = self.gpu_process

        self.dbg.SetAsync(True)
        self.addTearDownHook(lambda: self.dbg.SetAsync(False))
        self.assertSuccess(process.Continue())
        self.pull_events_until(
            lambda: process.GetState() == lldb.eStateRunning
            and gpu_process.GetState() == lldb.eStateRunning
        )
        # Pulling the GPU's stop interrupts the host.
        self.pull_events_until(lambda: gpu_process.GetState() == lldb.eStateStopped)
        hit_count = bkpt.GetHitCount()
        time.sleep(delay)
        self.assertSuccess(gpu_process.Continue())

        # Wait for a host stop that was not restarted.
        listener = self.dbg.GetListener()
        event = lldb.SBEvent()
        while True:
            self.assertTrue(
                listener.WaitForEvent(30, event), "timed out waiting for the host"
            )
            if lldb.SBProcess.GetProcessFromEvent(event).GetUniqueID() != (
                process.GetUniqueID()
            ):
                continue
            state = lldb.SBProcess.GetStateFromEvent(event)
            if state == lldb.eStateStopped and not (
                lldb.SBProcess.GetRestartedFromEvent(event)
            ):
                break
            self.assertNotEqual(state, lldb.eStateExited)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertEqual(bkpt.GetHitCount(), hit_count + 1)
        self.assertEqual(
            thread.GetFrameAtIndex(1).GetLineEntry().GetLine(),
            line_number("main.c", "// second host breakpoint"),
        )

    def test_continue_before_group_interrupt_lands(self):
        """Continue immediately to exercise an in-flight host interrupt.
        The next reported host stop should be its own breakpoint."""
        self.continue_gpu_before_host_stop_is_delivered(0)

    def test_continue_before_group_stop_is_delivered(self):
        """Give the host stop time to reach the queue before continuing.
        The next reported host stop should be its own breakpoint."""
        self.continue_gpu_before_host_stop_is_delivered(0.5)

    def test_user_halt_during_stale_group_interrupt(self):
        """Interrupting the host right after continuing the GPU, while the
        host's group interrupt for the ended group stop is in flight, stops the
        host for the user's interrupt, and that stop stops the GPU."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_SPIN)
        gpu_process = self.gpu_process

        self.dbg.SetAsync(True)
        self.addTearDownHook(lambda: self.dbg.SetAsync(False))
        self.assertSuccess(process.Continue())
        self.pull_events_until(
            lambda: process.GetState() == lldb.eStateRunning
            and gpu_process.GetState() == lldb.eStateRunning
        )
        # Stop the GPU, which interrupts the host, and pull the GPU's stop.
        # Then continue the GPU and interrupt the host at once.
        self.assertSuccess(gpu_process.Stop())
        self.pull_stops([gpu_process])
        self.assertSuccess(gpu_process.Continue())
        self.assertSuccess(process.Stop())
        self.pull_stops([process, gpu_process])
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonSignal)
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

    def test_gpu_dyld_stop_during_host_step(self):
        """A GPU stop that the client resumes from on its own does not
        interrupt a host step over a line."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_STEP_DYLD)
        gpu_process = self.gpu_process
        step_line = line_number("main.c", "// step over the dyld stop")
        after_line = line_number("main.c", "// after the dyld step")
        step_bp = target.BreakpointCreateByLocation("main.c", step_line)
        process.Continue()
        target.BreakpointDelete(step_bp.GetID())
        self.assertEqual(thread.GetFrameAtIndex(0).GetLineEntry().GetLine(), step_line)
        gpu_stop_id = gpu_process.GetStopID()

        thread.StepOver()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        self.assertEqual(thread.GetFrameAtIndex(0).GetLineEntry().GetLine(), after_line)
        self.assertState(gpu_process.GetState(), lldb.eStateStopped)
        self.assert_target_sync(gpu_process, target)
        # Two GPU stops: the dynamic loader stop, and the end of the step.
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

    def test_gpu_stop_during_false_conditions(self):
        """A group stop whose interrupt races a host breakpoint still evaluates
        the breakpoint's condition, which is false, so the host stops for
        eStopReasonTargetSync."""
        target, process, thread, _ = self.run_to_host_breakpoint(
            MODE_GPU_STOPS_DURING_CONDITIONS
        )
        bp = target.BreakpointCreateByName("host_conditional_breakpoint")
        bp.SetCondition("(g_sum = g_sum + 1) == 0")
        for _ in range(5):
            process.Continue()
            self.assert_target_sync(process, self.gpu_target)
            self.assertEqual(bp.GetHitCount(), 0)

    def test_plugin_leaves_the_host_to_the_group(self):
        """With target.group-stop-peers on, the client sends the plug-in its
        group policy, and the plug-in no longer halts the host itself."""
        target, process, thread, _ = self.run_to_host_breakpoint(MODE_PLUGIN_HALTS)

        process.Continue()
        self.assertState(process.GetState(), lldb.eStateStopped)
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertEqual(
            thread.GetFrameAtIndex(1).GetLineEntry().GetLine(),
            line_number("main.c", "// second host breakpoint"),
        )

    def test_off_by_default(self):
        """Without target.group-stop-peers, resuming the host leaves the GPU
        stopped, and a host stop leaves a running GPU running."""
        target, process, thread, _ = self.run_to_host_breakpoint(
            MODE_BREAKPOINT, group_stop_peers=False
        )
        gpu_process = self.gpu_process
        gpu_thread = gpu_process.GetThreadAtIndex(0)

        process.Continue()
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertState(gpu_process.GetState(), lldb.eStateStopped)
        self.assertStopReason(gpu_thread.GetStopReason(), lldb.eStopReasonTrace)

        self.dbg.SetAsync(True)
        self.assertSuccess(gpu_process.Continue())
        self.pull_events_until(lambda: gpu_process.GetState() == lldb.eStateRunning)
        self.dbg.SetAsync(False)
        process.Continue()
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertState(gpu_process.GetState(), lldb.eStateRunning)
