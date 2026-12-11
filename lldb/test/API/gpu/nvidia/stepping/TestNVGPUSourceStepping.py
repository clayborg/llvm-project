"""
Test source-level steps (`next` and `step`) of a GPU thread: divergent active
and parked lanes, reconvergence across `__syncthreads()`, stepping off the end
of a kernel, an exception raised during a step, and leaving user breakpoints in
place while stepping off them.
"""

import re

import lldb
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_decorators import WARP_STEPPING, skipUnlessNVGPU

from stepping import SOURCE, SteppingTestCase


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
