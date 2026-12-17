"""
Test run control on the GPU target while two launches of one kernel are
resident at the same time: an instruction step runs only the stepped thread's
warp, source-level steps end on the stepped thread in its launch, a breakpoint
in the other launch stops a `next` that runs the GPU, and `continue` runs both
launches on.
"""

from typing import Dict, List, Set, Tuple

import lldb
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_decorators import WARP_STEPPING, skipUnlessNVGPU
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase, ThreadGrid

SOURCE = "run_control.cu"
EXE = "run_control"
# The roles of the two launches, as the program numbers them.
STEPPED, OTHER = 0, 1
# The (x, y) shape of each launch's block, by role. Each launch is one warp.
BLOCK_SHAPES = {STEPPED: (32, 1), OTHER: (16, 2)}
LAUNCH_THREADS = 32
# What the program prints when both launches finish with the values they store
# when they run at the same time.
FINISHED = "32 of 32 stepped threads and 32 of 32 other threads finished"


class TestNVGPUConcurrentRunControl(NVGPUTestCaseBase):
    """Tests for run control with two launches resident on the GPU."""

    def run_to_both_launches(self) -> Tuple[lldb.SBBreakpoint, lldb.SBThread]:
        """Run the program until threads stop at the line that each thread
        of both launches runs once the two run at the same time, and return
        the breakpoint there and a thread stopped at it. Skip the test when
        the GPU ran the launches one after the other."""
        target = self.make_shared_target(EXE)
        self.run_to_cpu_line(SOURCE, "// before the launches", target=target)
        breakpoint = self.gpu_breakpoint(SOURCE, "// both launches")
        self.continue_cpu_and_wait_for_gpu_to_stop()
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]
        if not self.read_int_variable(thread.frame[0], "overlapped"):
            self.skipTest("the GPU did not run the two launches at the same time")
        return breakpoint, thread

    def continue_to_line(
        self, previous: lldb.SBBreakpoint, marker: str
    ) -> Tuple[lldb.SBBreakpoint, List[lldb.SBThread]]:
        """Disable `previous`, set a breakpoint at the line marked `marker`,
        and resume the GPU until threads stop there. Return the breakpoint
        and those threads."""
        previous.SetEnabled(False)
        breakpoint = self.gpu_breakpoint(SOURCE, marker)
        return breakpoint, self.continue_gpu_until_breakpoint(breakpoint)

    def release_other_launch(self, thread: lldb.SBThread) -> None:
        """Set `*release` to 1, which lets the other launch run on to the line
        for its breakpoint once the GPU runs. `thread` is a thread of either
        launch that stopped in RunControl."""
        release = self.read_int_variable(thread.frame[0], "release")
        self.memory_roundtrip(release, "global", 0, 1, thread)

    def threads_by_launch(
        self, grid: ThreadGrid
    ) -> Tuple[List[lldb.SBThread], List[lldb.SBThread]]:
        """Return the GPU threads of the launch `grid`, and those of the
        other launch, which must be one launch of as many threads."""
        own, others = [], []
        for thread in self.gpu_process.threads:
            (own if self.thread_grid(thread) == grid else others).append(thread)
        other_grids = {self.thread_grid(thread) for thread in others}
        self.assertEqual(len(other_grids), 1, f"the grids besides {grid}")
        self.assertEqual(len(own), LAUNCH_THREADS, f"the threads of grid {grid}")
        self.assertEqual(
            len(others), LAUNCH_THREADS, f"the threads of grid {other_grids}"
        )
        return own, others

    @staticmethod
    def pcs(threads: List[lldb.SBThread]) -> Dict[int, int]:
        """Return the PC of each of `threads`, by thread ID."""
        return {thread.GetThreadID(): thread.frame[0].GetPC() for thread in threads}

    def assert_step_ended_in_launch(
        self, thread: lldb.SBThread, grid: ThreadGrid, step: str
    ) -> None:
        """After `step` of `thread`, a thread of the launch `grid`, `thread`
        must still be in that launch, and so must the GPU's selected thread.
        No other thread of either launch may have a stop reason: the threads
        of the other launch, which run whenever the step runs the GPU, did not
        stop for anything."""
        self.assertEqual(
            self.thread_grid(thread), grid, f"the grid of {thread.GetName()}"
        )
        selected = self.gpu_process.GetSelectedThread()
        self.assertEqual(
            self.thread_grid(selected),
            grid,
            f"the grid of the selected thread, {selected.GetName()}, after {step}",
        )
        stopped = [
            f"{other.GetName()} of grid {self.thread_grid(other)}: "
            f"{other.GetStopDescription(256)}"
            for other in self.gpu_process.threads
            if other.GetThreadID() != thread.GetThreadID()
            and other.GetStopReason()
            not in (lldb.eStopReasonNone, lldb.eStopReasonInvalid)
        ]
        self.assertEqual(stopped, [], f"threads with a stop reason after {step}")

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_leaves_the_other_launch_where_it_is(self):
        """`stepi` of a thread of one launch runs only that thread's warp. The
        threads of the other launch, stopped at a breakpoint, stay where they
        are, and the step neither counts nor reports another hit of that
        breakpoint: the stop is the step's, on the stepped thread. When the
        GPU runs on, each thread of the other launch has hit the breakpoint
        once."""
        both, thread = self.run_to_both_launches()
        self.release_other_launch(thread)
        breakpoint, released = self.continue_to_line(both, "// other launch released")
        others, stepped = self.threads_by_launch(self.thread_grid(released[0]))
        self.assertEqual(
            {other.GetThreadID() for other in released},
            {other.GetThreadID() for other in others},
            f"the threads at {breakpoint}, which are those of the other launch",
        )
        stepped_ids = {candidate.GetThreadID() for candidate in stepped}
        thread = self.find_some_thread(
            lambda candidate: candidate.GetThreadID() in stepped_ids
            and candidate.IsActive(),
            "of the stepped launch that is active",
        )
        hits = breakpoint.GetHitCount()
        other_pcs = self.pcs(others)
        pc = thread.frame[0].GetPC()

        self.step_gpu_instruction(thread)
        self.assertNotEqual(thread.frame[0].GetPC(), pc, f"PC of {thread.GetName()}")
        self.assertEqual(
            self.pcs(others), other_pcs, "PCs of the other launch's threads"
        )
        self.assertEqual(breakpoint.GetHitCount(), hits, f"hits of {breakpoint}")
        self.assertEqual(
            {other.GetStopReason() for other in others},
            {lldb.eStopReasonBreakpoint},
            "stop reasons of the other launch's threads, which keep their stop",
        )
        self.assertEqual(
            self.gpu_process.GetSelectedThread().GetThreadID(),
            thread.GetThreadID(),
            "the selected thread after `stepi`",
        )

        self.continue_gpu_to_exit(keep_breakpoints=True)
        self.assert_stdout_contains(FINISHED)
        self.assertEqual(
            breakpoint.GetHitCount(),
            LAUNCH_THREADS,
            f"hits of {breakpoint} once the launches finished",
        )

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_breakpoint_in_the_other_launch_stops_next(self):
        """While a `next` runs a thread of the stepped launch over the line
        where it waits for the other launch, the step runs the GPU, and with
        it the other launch, whose threads stop at a breakpoint. The stop
        reports those threads, in their own launch, before the step
        completes, and a `continue` then completes the step, on the stepped
        thread in its launch."""
        both, _ = self.run_to_both_launches()
        wait, stepped = self.continue_to_line(both, "// wait for the other launch")
        wait.SetEnabled(False)
        thread = stepped[0]
        grid = self.thread_grid(thread)
        breakpoint = self.gpu_breakpoint(SOURCE, "// other launch released")
        self.release_other_launch(thread)

        step = self.start_gpu_step_over(thread)
        self.wait_for_gpu_step(step)
        self.assertNotEqual(
            thread.GetStopReason(),
            lldb.eStopReasonPlanComplete,
            f"stop reason of {thread.GetName()}: {step} completed",
        )
        others = self.assert_gpu_stop_at_breakpoint(breakpoint)
        self.assertEqual(len(others), LAUNCH_THREADS, f"threads at {breakpoint}")
        other_grids = {self.thread_grid(other) for other in others}
        self.assertEqual(len(other_grids), 1, f"the grids at {breakpoint}")
        self.assertNotIn(grid, other_grids, f"the grids at {breakpoint}")

        self.continue_gpu_until_stop_reason(
            lldb.eStopReasonPlanComplete, max_continues=1
        )
        self.assert_gpu_step_complete(
            thread, step, line_number(SOURCE, "// after the wait")
        )
        self.assertEqual(
            self.thread_grid(thread), grid, f"the grid of {thread.GetName()}"
        )
        self.continue_gpu_to_exit()
        self.assert_stdout_contains(FINISHED)

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_source_steps_end_in_the_stepped_launch(self):
        """`next`, `step` into a device function and a step out of it, of a
        thread of the stepped launch, run every device whenever they run the
        GPU to a breakpoint of their own, and so run the other launch too,
        which waits meanwhile. Each step ends on the stepped thread, in its
        launch, and no thread of either launch stops for anything else."""
        both, _ = self.run_to_both_launches()
        start, stepped = self.continue_to_line(both, "// stepped launch")
        start.SetEnabled(False)
        thread = stepped[0]
        grid = self.thread_grid(thread)

        self.step_over_gpu_thread(thread, line_number(SOURCE, "// framed call"))
        self.assert_step_ended_in_launch(thread, grid, "`next`")
        self.step_into_gpu_thread(
            thread, line_number(SOURCE, "// first line of framed callee")
        )
        self.assertTrue(
            thread.frame[0].GetFunctionName().startswith("Framed("),
            f"the function after `step`: {thread.frame[0].GetFunctionName()}",
        )
        self.assert_step_ended_in_launch(thread, grid, "`step`")
        self.step_out_gpu_thread(thread, line_number(SOURCE, "// after framed call"))
        self.assert_step_ended_in_launch(thread, grid, "the step out")

        self.release_other_launch(thread)
        self.continue_gpu_to_exit()
        self.assert_stdout_contains(FINISHED)

    def test_continue_runs_both_launches(self):
        """`continue` resumes every device, and so both launches: each thread
        of the two launches stops once at the line that both run, with the
        grid, thread indices and block dimensions of its own launch, however
        many continues that takes, and both launches then finish."""
        both, _ = self.run_to_both_launches()
        grids: Dict[int, Set[ThreadGrid]] = {}

        def check(thread: lldb.SBThread) -> None:
            frame = thread.frame[0]
            role = self.read_int_variable(frame, "role")
            self.assertIn(role, BLOCK_SHAPES, f"role of {thread.GetName()}")
            grids.setdefault(role, set()).add(self.thread_grid(thread))
            width, height = BLOCK_SHAPES[role]
            block, index = self.thread_coords(thread)
            self.assertEqual(block, (0, 0, 0), f"blockIdx of {thread.GetName()}")
            self.assertIn(
                index,
                {(x, y, 0) for y in range(height) for x in range(width)},
                f"threadIdx of {thread.GetName()} in launch {role}",
            )
            self.assertEqual(
                self.read_vec3_register(frame, "blockDim"),
                [width, height, 1],
                f"blockDim of {thread.GetName()} in launch {role}",
            )

        self.for_each_thread_at_breakpoint(
            both, 2 * LAUNCH_THREADS, check, by_launch=True
        )
        self.assertEqual(
            {role: len(role_grids) for role, role_grids in grids.items()},
            {STEPPED: 1, OTHER: 1},
            f"the grids of each launch: {grids}",
        )
        self.assertNotEqual(grids[STEPPED], grids[OTHER], "the grids of the launches")

        self.release_other_launch(self.assert_gpu_stop_at_breakpoint(both)[0])
        self.continue_gpu_to_exit()
        self.assert_stdout_contains(FINISHED)
