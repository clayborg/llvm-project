"""
Test source-level steps (`next` and `step`) of a GPU thread: divergent active
and parked lanes, reconvergence across `__syncthreads()`, stepping off the end
of a kernel, an exception raised during a step, and leaving user breakpoints in
place while stepping off them. Also cover device calls, thread selection, and
steps interrupted by another warp.
"""

import re
import time
from typing import List, Tuple

import lldb
from lldbsuite.test.decorators import expectedFailureAll
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_decorators import WARP_STEPPING, skipUnlessNVGPU

from stepping import SOURCE, SteppingTestCase

# The functions that the source-level steps go through.
SOURCE_STEPS = "SourceSteps(unsigned int*)"
FRAMED = "Framed(unsigned int*, unsigned int)"
CALLS_LEAF = "CallsLeaf(unsigned int*)"
LEAF = "Leaf(unsigned int*)"


class TestNVGPUSourceStepping(SteppingTestCase):
    @skipUnlessNVGPU(WARP_STEPPING)
    def test_next_on_divergent_active_lane_within_branch(self):
        """`next` on an active lane inside a divergent branch stops at the next
        line of that branch while the warp's other lanes remain parked."""
        thread = self.run_to_kernel_line("diverge", "// odd branch first")
        warp = self.warp_threads(thread)
        self.assertTrue(thread.IsActive())
        self.assertEqual(sum(1 for t in warp if t.IsActive()), 16)

        self.step_over_gpu_thread(thread, line_number(SOURCE, "// odd branch second"))
        self.assertTrue(thread.IsActive())
        self.assertEqual(sum(1 for t in self.warp_threads(thread) if t.IsActive()), 16)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_next_on_divergent_active_lane_to_reconvergence(self):
        """`next` from the last line of a divergent branch completes at the
        reconverged line after the branch."""
        thread = self.run_to_kernel_line("diverge", "// odd branch second")
        self.assertTrue(thread.IsActive())

        self.step_over_gpu_thread(
            thread, line_number(SOURCE, "// divergent reconvergence")
        )
        self.assertEqual([t.IsActive() for t in self.warp_threads(thread)], [True] * 32)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_next_on_divergent_inactive_lane(self):
        """`next` on a lane parked on the other path of a divergent branch
        advances the warp until that lane runs its line and stops at its next
        line."""
        active = self.run_to_kernel_line("diverge", "// odd branch first")
        waiting = next(t for t in self.warp_threads(active) if not t.IsActive())
        self.assertEqual(
            waiting.frame[0].GetLineEntry().GetLine(),
            line_number(SOURCE, "// even branch call"),
        )

        self.step_over_gpu_thread(waiting, line_number(SOURCE, "// even branch second"))
        self.assertTrue(waiting.IsActive())
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_step_into_on_divergent_inactive_lane(self):
        """`step` on a lane parked at a device call on the other path of a
        divergent branch reactivates the lane and stops inside the callee."""
        active = self.run_to_kernel_line("diverge", "// odd branch first")
        waiting = next(t for t in self.warp_threads(active) if not t.IsActive())
        self.assertEqual(
            waiting.frame[0].GetLineEntry().GetLine(),
            line_number(SOURCE, "// even branch call"),
        )

        self.step_into_gpu_thread(waiting, line_number(SOURCE, "// enter device call"))
        self.assertTrue(waiting.IsActive())
        self.assertIn("Called", waiting.frame[0].GetFunctionName())
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_next_over_syncthreads_reconverges_warp(self):
        """Stepping from a divergent branch over `__syncthreads()` stops at the
        line after the barrier with all 32 lanes of the warp active."""
        thread = self.run_to_kernel_line("dbarrier", "// odd before barrier")
        self.assertEqual(sum(1 for t in self.warp_threads(thread) if t.IsActive()), 16)

        self.step_over_gpu_thread(thread, line_number(SOURCE, "// divergent barrier"))
        self.step_over_gpu_thread(
            thread, line_number(SOURCE, "// after divergent barrier")
        )
        self.assertEqual([t.IsActive() for t in self.warp_threads(thread)], [True] * 32)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_next_off_end_of_kernel(self):
        """`next` from the last source line of a kernel stops with SIGSTOP when
        the kernel's last warp exits, and the program runs on from there."""
        thread = self.run_to_kernel_line("diverge", "// divergent reconvergence")
        before_exit = self.break_before_host_exit()
        self.start_gpu_step_over(thread)
        self.wait_for_gpu_to_stop()
        # Either `next` stops at the closing brace first and a second `next`
        # exits the kernel, or the first `next` exits the kernel directly.
        if thread.IsValid() and thread.GetStopReason() == lldb.eStopReasonPlanComplete:
            self.start_gpu_step_over(thread)
            self.wait_for_gpu_to_stop()
        self.assertEqual(
            self.gpu_process.GetNumThreads(), 1, self._describe_gpu_threads()
        )
        self.assert_stopped_by_signal(self.gpu_process.GetSelectedThread(), "SIGSTOP")
        self.continue_past_kernel_exit(before_exit)

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_exception_interrupts_next(self):
        """An exception raised while `next` steps a line stops the faulting
        lane with `eStopReasonException`. The other lanes of its warp stay
        parked at their own PCs."""
        self.run_to_kernel_line("fault", "// before fault")
        thread = self.select_gpu_thread(threadidx=(5,))
        self.step_over_gpu_thread(thread, line_number(SOURCE, "// fault branch"))
        fault_line = line_number(SOURCE, "// faulting store")
        for _ in range(4):
            if thread.frame[0].GetLineEntry().GetLine() == fault_line:
                break
            self.start_gpu_step_over(thread)
            self.wait_for_gpu_to_stop()
            self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        else:
            self.fail("stepping did not reach the faulting store line")

        self.assertTrue(thread.IsActive())
        parked_pcs = {
            lane.GetThreadID(): lane.frame[0].GetPC()
            for lane in self.warp_threads(thread)
            if not lane.IsActive()
        }
        self.assertEqual(len(parked_pcs), 31)
        self.assertNotIn(lldb.LLDB_INVALID_ADDRESS, parked_pcs.values())
        self.assertNotIn(thread.frame[0].GetPC(), parked_pcs.values())

        self.start_gpu_step_over(thread)
        self.wait_for_gpu_to_stop()
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonException)
        self.assertEqual(
            self.gpu_process.GetSelectedThread().GetThreadID(),
            thread.GetThreadID(),
        )
        self.assertTrue(thread.IsActive())
        self.assertEqual(
            {
                lane.GetThreadID(): lane.frame[0].GetPC()
                for lane in self.warp_threads(thread)
                if not lane.IsActive()
            },
            parked_pcs,
            "parked lanes and their PCs at the exception stop",
        )

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_next_off_breakpoint_leaves_user_breakpoint_in_place(self):
        """`next` from an enabled user breakpoint steps off it without sending
        `z0` or `Z0` for that breakpoint's address."""
        breakpoint, thread = self.run_to_kernel_breakpoint(
            "diverge", "// odd branch first", keep_breakpoint=True
        )
        self.assertEqual(breakpoint.GetNumLocations(), 1)
        bp_addr = breakpoint.GetLocationAtIndex(0).GetLoadAddress()
        hits = breakpoint.GetHitCount()

        sent = self.gpu_packets_sent_during(
            lambda: self.step_over_gpu_thread(
                thread, line_number(SOURCE, "// odd branch second")
            )
        )
        self.assertEqual(breakpoint.GetHitCount(), hits)
        user_bp_packet = re.compile(rf"\$[zZ]0,{bp_addr:x},")
        mutations = [line for line in sent if user_bp_packet.search(line)]
        self.assertEqual(
            mutations, [], f"packets touching user breakpoint 0x{bp_addr:x}"
        )
        self.continue_gpu_to_exit()

    def run_to_other_warp_wait(self, kernel: str) -> Tuple[lldb.SBThread, int]:
        """Run OtherWarp, as the program's argument `kernel` launches it, to
        the line where its first warp waits for the second, and release the
        second warp. Return a thread of the first warp, which stopped there,
        and the address of the flag that releases the warps."""
        thread = self.run_to_kernel_line(kernel, "// wait for the other warp")
        self.assertLess(self.thread_coords(thread)[1][0], 32, thread.GetName())
        release = self.read_int_variable(thread.frame[0], "release")
        self.memory_roundtrip(release, "global", 0, 1, thread)
        return thread, release

    def other_warp(self) -> List[lldb.SBThread]:
        """Return the threads of OtherWarp's second warp."""
        return [
            t for t in self.gpu_process.threads if self.thread_coords(t)[1][0] >= 32
        ]

    def assert_step_interrupted(self, thread: lldb.SBThread, step: str) -> None:
        """The GPU must have stopped before the step of `thread` that `step`
        describes, as start_gpu_step_over returns it, completed."""
        self.assertNotEqual(
            thread.GetStopReason(),
            lldb.eStopReasonPlanComplete,
            f"stop reason of {thread.GetName()}: {step} completed",
        )

    def complete_interrupted_step(self, thread: lldb.SBThread, step: str) -> None:
        """Continue the GPU once, which must complete the step of `thread`
        that `step` describes, as start_gpu_step_over returns it. The step
        was over the line where OtherWarp's first warp waits."""
        self.continue_gpu_until_stop_reason(
            lldb.eStopReasonPlanComplete, max_continues=1
        )
        self.assert_gpu_step_complete(
            thread, step, line_number(SOURCE, "// after the wait")
        )

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_next_over_device_call(self):
        """`next` on a line that calls a device function runs the call, and
        stops at the next line of the kernel. The stepped thread is not the
        first of its warp, which lldb-server names when the warp stops."""
        first = self.run_to_kernel_line("source", "// framed call")
        thread = next(
            t for t in self.warp_threads(first) if self.thread_coords(t)[1][0] == 5
        )
        self.step_over_gpu_thread(thread, line_number(SOURCE, "// device printf"))
        self.assert_frame_at(thread.frame[0], SOURCE_STEPS, SOURCE, "// device printf")
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    @expectedFailureAll(
        "in asynchronous mode, a step that ends at its temporary breakpoint "
        "leaves the process's selected thread at the first thread that "
        "lldb-server reports at that breakpoint, which need not be the "
        "stepped thread; only the command line's handling of the stop event "
        "selects the thread whose step completed"
    )
    def test_next_selects_the_stepped_thread(self):
        """After `thread select` picks a thread that is not the first of its
        warp, a `next` of a line without a call leaves that thread as the
        process's selected thread, which an SB API client in asynchronous
        mode reads without handling the stop event as the command line
        does."""
        self.run_to_kernel_line("source", "// line without call")
        thread = self.select_gpu_thread(blockidx=[0], threadidx=[5])
        self.step_over_gpu_thread(thread, line_number(SOURCE, "// framed call"))
        self.assert_selected_gpu_thread(thread, "after `next`")
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_step_into_noinline_function(self):
        """`step` on a line that calls a device function stops at the first
        line of the function, after its prologue, with the kernel as the
        caller. The function has a stack frame, so its CFA is below the
        kernel's."""
        thread = self.run_to_kernel_line("source", "// framed call")
        self.step_into_gpu_thread(
            thread, line_number(SOURCE, "// first line of framed callee")
        )
        callee, caller = thread.frame[0], thread.frame[1]
        self.assert_frame_at(callee, FRAMED, SOURCE, "// first line of framed callee")
        self.assert_after_prologue(callee)
        self.assert_frame_at(caller, SOURCE_STEPS, SOURCE, "// framed call")
        self.assertLess(callee.GetCFA(), caller.GetCFA(), "CFAs of Framed and caller")
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    @expectedFailureAll(
        "lldb cannot order a callee and caller frame that have the same CFA, "
        "so `step` into such a callee stops at its entry before the prologue"
    )
    def test_step_into_callee_with_caller_cfa(self):
        """A kernel without a stack frame and a function it calls that has
        none either have the same CFA, because a call leaves the stack pointer
        as it was. `step` still stops at the first line of the function, after
        its prologue, and a `step` past the function's last line stops in the
        kernel."""
        thread = self.run_to_kernel_line("leaf", "// leaf call")
        kernel_cfa = thread.frame[0].GetCFA()
        step = self.start_gpu_step_into(thread)
        self.wait_for_gpu_step(step)
        # The frame shape that the test is for, before what the step did.
        callee, caller = thread.frame[0], thread.frame[1]
        self.assertEqual(callee.GetFunctionName(), LEAF, f"function after {step}")
        self.assertEqual(caller.GetFunctionName(), CALLS_LEAF, f"caller after {step}")
        self.assertEqual(callee.GetCFA(), caller.GetCFA(), "CFAs of Leaf and caller")
        self.assertEqual(caller.GetCFA(), kernel_cfa, "CFA of CallsLeaf")

        self.assert_gpu_step_complete(
            thread, step, line_number(SOURCE, "// first line of leaf callee")
        )
        self.assert_after_prologue(thread.frame[0])
        for marker in ("// last line of leaf callee", "// end of leaf callee"):
            self.step_into_gpu_thread(thread, line_number(SOURCE, marker))
            self.assert_frame_at(thread.frame[0], LEAF, SOURCE, marker)
        self.step_into_gpu_thread(thread, line_number(SOURCE, "// after leaf call"))
        self.assert_frame_at(thread.frame[0], CALLS_LEAF, SOURCE, "// after leaf call")
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_step_on_line_without_call(self):
        """`step` on a line that calls nothing stops where `next` stops: at
        the first instruction of the next line."""
        thread = self.run_to_kernel_line("source", "// line without call")
        self.step_into_gpu_thread(thread, line_number(SOURCE, "// framed call"))
        frame = thread.frame[0]
        self.assert_frame_at(frame, SOURCE_STEPS, SOURCE, "// framed call")
        self.assertEqual(
            frame.GetPC(),
            frame.GetLineEntry().GetStartAddress().GetLoadAddress(self.gpu_target),
            "PC at the start of the line",
        )
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_step_over_function_without_debug_info(self):
        """`step` on a line that calls a function without debug information,
        such as device printf, runs the call and stops at the next line of
        the kernel."""
        thread = self.run_to_kernel_line("source", "// device printf")
        self.step_into_gpu_thread(thread, line_number(SOURCE, "// after device printf"))
        self.assert_frame_at(
            thread.frame[0], SOURCE_STEPS, SOURCE, "// after device printf"
        )
        self.continue_gpu_to_exit()
        self.assert_stdout_contains("thread 0", "thread 31")

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_step_out_of_device_function(self):
        """One step-out from inside Framed returns to its caller."""
        thread = self.run_to_kernel_line("source", "// first line of framed callee")
        callee, caller = thread.frame[0], thread.frame[1]
        self.assert_frame_at(callee, FRAMED, SOURCE, "// first line of framed callee")
        self.assert_frame_at(caller, SOURCE_STEPS, SOURCE, "// framed call")
        self.assertLess(callee.GetCFA(), caller.GetCFA())

        self.step_out_gpu_thread(thread, line_number(SOURCE, "// device printf"))
        self.assert_frame_at(thread.frame[0], SOURCE_STEPS, SOURCE, "// device printf")
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_step_past_function_end(self):
        """`step` on the last line of a device function returns from it, and
        stops at the next line of the caller."""
        thread = self.run_to_kernel_line("source", "// end of framed callee")
        self.step_into_gpu_thread(thread, line_number(SOURCE, "// device printf"))
        self.assert_frame_at(thread.frame[0], SOURCE_STEPS, SOURCE, "// device printf")
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_other_warp_hits_same_breakpoint_during_next(self):
        """A step off a shared breakpoint stops when the second warp hits it.
        Continuing completes the first warp's step over the call."""
        breakpoint, thread = self.run_to_kernel_breakpoint(
            "shared-breakpoint", "// shared call", keep_breakpoint=True
        )
        self.assertLess(self.thread_coords(thread)[1][0], 32)
        pc = thread.frame[0].GetPC()
        release = self.read_int_variable(thread.frame[0], "release")
        self.memory_roundtrip(release, "global", 0, 1, thread)

        step = self.start_gpu_step_over(thread)
        self.wait_for_gpu_step(step)
        self.assert_step_interrupted(thread, step)
        stopped = self.assert_gpu_stop_at_breakpoint(breakpoint)
        selected = self.gpu_process.GetSelectedThread()
        self.assertIn(selected.GetThreadID(), [t.GetThreadID() for t in stopped])
        self.assertGreaterEqual(self.thread_coords(selected)[1][0], 32)
        self.assertEqual(selected.frame[0].GetPC(), pc)

        self.continue_gpu_until_stop_reason(
            lldb.eStopReasonPlanComplete, max_continues=1
        )
        self.assert_gpu_step_complete(
            thread, step, line_number(SOURCE, "// after shared call")
        )
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_breakpoint_in_other_warp_stops_next(self):
        """While a `next` runs the GPU, another warp that hits a breakpoint
        stops the step, and the stop reports the breakpoint. A `continue` then
        completes the step."""
        thread, _ = self.run_to_other_warp_wait("other")
        breakpoint = self.gpu_breakpoint(SOURCE, "// other warp released")
        step = self.start_gpu_step_over(thread)
        self.wait_for_gpu_step(step)
        self.assert_step_interrupted(thread, step)
        stopped = self.assert_gpu_stop_at_breakpoint(breakpoint)
        self.assertEqual(
            {self.thread_coords(t) for t in stopped},
            {self.thread_coords(t) for t in self.other_warp()},
            f"threads at {breakpoint}",
        )
        self.complete_interrupted_step(thread, step)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_trap_in_other_warp_stops_next(self):
        """While a `next` runs the GPU, another warp that runs into a trap
        stops the step with SIGTRAP. A `continue` then completes the step."""
        thread, _ = self.run_to_other_warp_wait("other-trap")
        step = self.start_gpu_step_over(thread)
        self.wait_for_gpu_step(step)
        self.assert_step_interrupted(thread, step)
        others = self.other_warp()
        self.assertEqual(len(others), 32, self._describe_gpu_threads())
        trap_line = line_number(SOURCE, "// other warp trap")
        for other in others:
            self.assert_stopped_by_signal(other, "SIGTRAP")
            self.assertIn(
                trap_line,
                [frame.GetLineEntry().GetLine() for frame in other.frames],
                f"lines of the frames of {other.GetName()}",
            )
        self.complete_interrupted_step(thread, step)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_memory_fault_in_other_warp_stops_next(self):
        """A memory fault in the second warp interrupts the first warp's
        `next` before the stepped thread leaves its wait loop."""
        thread, _ = self.run_to_other_warp_wait("other-warp-mmu-fault")
        step = self.start_gpu_step_over(thread)
        self.wait_for_gpu_step(step)

        faulting = self.gpu_process.GetSelectedThread()
        self.assertStopReason(faulting.GetStopReason(), lldb.eStopReasonException)
        self.assertIn(self.thread_coords(faulting)[1][0], range(32, 64))
        self.assertRegex(faulting.GetStopDescription(256), "Illegal Address|MMU Fault")
        self.assert_step_interrupted(thread, step)
        self.assertEqual(
            thread.frame[0].GetLineEntry().GetLine(),
            line_number(SOURCE, "// wait for the other warp"),
        )

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_temporary_breakpoint_ignored_for_other_warps(self):
        """The breakpoint that a `next` sets at the branch of the line's loop
        stops only the stepped thread. The other warp runs the line, and so
        passes the breakpoint, before it lets the stepped warp leave the loop.
        The step stops once, on the stepped thread."""
        thread, release = self.run_to_other_warp_wait("other")
        self.step_over_gpu_thread(thread, line_number(SOURCE, "// after the wait"))
        # The other warp stores 2 after it runs the line.
        self.assertEqual(
            int.from_bytes(self.read_gpu_memory(release, "global", 4), "little"), 2
        )
        coords = self.thread_coords(thread)
        stopped = [
            f"{t.GetName()}: {t.GetStopDescription(256)}"
            for t in self.gpu_process.threads
            if self.thread_coords(t) != coords
            and t.GetStopReason() not in (lldb.eStopReasonNone, lldb.eStopReasonInvalid)
        ]
        self.assertEqual(stopped, [], f"threads with a stop reason other than {thread}")
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    @expectedFailureAll(
        "when another warp hits next's internal breakpoint, LLDB resumes the "
        "GPU but leaves the host stopped for target sync"
    )
    def test_host_resumes_after_other_warp_hits_step_breakpoint(self):
        """The host runs again after the second warp hits next's breakpoint."""
        if not self.cpu_stops_with_gpu():
            self.skipTest("the test requires CPU target-sync stops")
        thread = self.run_to_kernel_line("host-resume", "// step over host wait")
        self.assertLess(self.thread_coords(thread)[1][0], 32)

        other_tids = {t.GetThreadID() for t in self.other_warp()}
        release = self.read_int_variable(thread.frame[0], "release")
        self.memory_roundtrip(release, "global", 0, 1, thread)

        # Resume the host from the setup breakpoint before starting next.
        # The wait for step completion must leave subsequent CPU stops alone.
        self.assertTrue(
            self.wait_until(self._cpu_held_for_target_sync, 30),
            "the host stopped for target sync at the setup breakpoint",
        )
        self._keep_cpu_running(deadline=time.monotonic() + 30)
        self.assertState(self.cpu_process.GetState(), lldb.eStateRunning)

        # Warp B must pass the breakpoint to signal the host. Only the host
        # can release warp A, so an unhandled target-sync stop stalls the step.
        self.step_over_gpu_thread(thread, line_number(SOURCE, "// after host wait"))
        pc = thread.frame[0].GetPC()
        packets = iter(self.packet_history(self.gpu_process))
        self.assertTrue(
            any(f"$Z0,{pc:x}," in line for line in packets),
            f"next installed a breakpoint at the return site {pc:#x}",
        )
        # The protocol reports this hit even though no public stop is due.
        stop = next((line for line in packets if "read packet: $T" in line), "")
        self.assertIn("reason:breakpoint;", stop)
        self.assertTrue(
            any(f"thread:{tid:x};" in stop for tid in other_tids),
            "the second warp hit the return-site breakpoint first",
        )
        self.continue_gpu_to_exit()
        self.assert_stdout_contains("host acknowledged the second warp")
