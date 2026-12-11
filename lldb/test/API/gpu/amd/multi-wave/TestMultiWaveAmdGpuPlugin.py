"""
Basic tests for the AMDGPU plugin with a multi-wave kernel.
"""

from collections import Counter

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from amdgpu_testcase import *

SHADOW_THREAD_NAME = "AMD Native Shadow Thread"

# multi-wave.hip launches dim3(2, 2, 2) blocks of dim3(5, 4, 6) threads. These
# are properties of the kernel launch, so they hold for any wave size.
NUM_BLOCKS = 2 * 2 * 2
THREADS_PER_BLOCK = 5 * 4 * 6
TOTAL_THREADS = NUM_BLOCKS * THREADS_PER_BLOCK


class BasicAmdGpuTestCase(AmdGpuTestCaseBase):
    def run_to_breakpoint(self):
        # GPU breakpoint should get hit by at least one thread.
        source = "multi-wave.hip"
        gpu_threads_at_bp = self.run_to_gpu_breakpoint(source, "// GPU BREAKPOINT")
        self.assertNotEqual(
            None, gpu_threads_at_bp, "GPU should be stopped at breakpoint"
        )

        return gpu_threads_at_bp

    def get_wave_layout(self):
        """Return (wave_size, waves_per_block, lanes_per_block) for this kernel.

        A workgroup is filled with full waves and whatever is left over ends up
        in a shorter final wave, so on wave64 a block of 120 work items is a
        wave of 64 lanes and one of 56, while on wave32 it is three of 32 and
        one of 24.
        """
        wave_size = self.get_wave_size()
        self.assertIn(wave_size, (32, 64), f"implausible wave size {wave_size}")
        waves_per_block = -(-THREADS_PER_BLOCK // wave_size)
        last_wave_lanes = THREADS_PER_BLOCK - (waves_per_block - 1) * wave_size
        lanes_per_block = [wave_size] * (waves_per_block - 1) + [last_wave_lanes]
        return wave_size, waves_per_block, lanes_per_block

    def test_num_threads(self):
        """Test that we get one thread per wave, with a lane per work item."""
        self.build()
        gpu_threads_at_breakpoint = self.run_to_breakpoint()

        # We launch 960 work items (8 blocks * 120 per block); each block is
        # one wave per wave_size work items.
        _, waves_per_block, lanes_per_block = self.get_wave_layout()
        gpu_threads = self.gpu_process.threads
        self.assertEqual(len(gpu_threads), NUM_BLOCKS * waves_per_block)
        self.assertEqual(self.num_lanes(gpu_threads), TOTAL_THREADS)

        # But not all waves may reach the breakpoint at the same time. So here
        # we check that at least one wave is stopped at the breakpoint. The
        # smallest wave is the partial one at the end of a block, which is 56
        # lanes on wave64 and 24 on wave32.
        self.assertGreaterEqual(len(gpu_threads_at_breakpoint), 1)
        self.assertGreaterEqual(
            self.num_lanes(gpu_threads_at_breakpoint), min(lanes_per_block)
        )

    def test_step_over_from_multi_wave_breakpoint(self):
        """Test stepping when multiple GPU waves are stopped at a breakpoint."""
        self.build()

        source = "multi-wave.hip"
        gpu_threads_at_breakpoint = self.run_to_breakpoint()
        self.step_over_gpu_thread(
            gpu_threads_at_breakpoint[0], line_number(source, "// GPU STEP OVER")
        )

    def test_waves_and_lanes_across_waves(self):
        """Test the threads and lanes of a kernel that spans many waves."""
        self.build()
        self.run_to_breakpoint()

        # Work out the wave layout this kernel must produce on this hardware.
        wave_size, waves_per_block, lanes_per_block = self.get_wave_layout()
        gpu_threads = self.gpu_process.threads
        self.assertEqual(len(gpu_threads), NUM_BLOCKS * waves_per_block)

        # Each thread is a different wave.
        simd_ids = [thread.GetSIMD() for thread in gpu_threads]
        self.assertNotIn(lldb.LLDB_INVALID_SIMD_ID, simd_ids)
        self.assertEqual(len(set(simd_ids)), len(gpu_threads))

        # A workgroup that is not a multiple of the wave size ends in a partial
        # wave. On wave64 that means each of the 8 blocks contributes a wave of
        # 64 lanes and one of 56.
        self.assertEqual(
            Counter(thread.GetNumLanes() for thread in gpu_threads),
            Counter(lanes_per_block * NUM_BLOCKS),
        )

        for thread in gpu_threads:
            num_lanes = thread.GetNumLanes()
            # Only lanes of the wave can be active.
            self.assertEqual(thread.GetActiveLaneMask() >> num_lanes, 0)
            # The selected lane is a lane of the wave, and the lane id names it.
            self.assertLess(thread.GetSelectedLane(), num_lanes)
            self.assertEqual(thread.GetLaneID(), thread.GetSelectedLane())
            self.assertFalse(thread.SetSelectedLane(num_lanes))

        # Thread ids are unique.
        self.assertEqual(
            len({thread.GetThreadID() for thread in gpu_threads}), len(gpu_threads)
        )

    def test_step_over_preserves_selected_lane(self):
        """Stop multiple waves at one breakpoint, then select a non-first lane
        in wave B and step it while wave A remains stopped. The completed step
        must select wave B with the same lane, keep wave A's original stop
        reason intact, and report wave B through qC."""
        self.build()
        source = "multi-wave.hip"
        gpu_threads = self.run_to_breakpoint()
        self.assertGreaterEqual(len(gpu_threads), 2)

        wave_a_thread = self.gpu_process.GetSelectedThread()
        self.assertEqual(lldb.eStopReasonBreakpoint, wave_a_thread.GetStopReason())
        wave_b_thread = next(
            thread
            for thread in gpu_threads
            if thread.GetThreadID() != wave_a_thread.GetThreadID()
        )
        self.assertGreater(wave_b_thread.GetNumLanes(), 1)
        self.assertTrue(wave_b_thread.GetActiveLaneMask() & 0b10, "lane 1 is active")

        # A non-first lane makes falling back to the wave's first lane visible.
        stepped_tid = wave_b_thread.GetThreadID()
        before_pc = wave_b_thread.GetFrameAtIndex(0).GetPC()

        self.prepare_for_gpu_step()
        self.setAsync(False)
        self.select_lane(wave_b_thread, 1)

        error = lldb.SBError()
        wave_b_thread.StepOver(lldb.eOnlyDuringStepping, error)
        self.assertSuccess(error, "step over GPU thread")

        selected_thread = self.gpu_process.GetSelectedThread()
        self.assertEqual(stepped_tid, selected_thread.GetThreadID())
        self.assertEqual(1, selected_thread.GetSelectedLane())
        self.assertEqual(lldb.eStopReasonPlanComplete, selected_thread.GetStopReason())
        self.assertNotEqual(before_pc, selected_thread.GetFrameAtIndex(0).GetPC())
        self.assertEqual(
            line_number(source, "// GPU STEP OVER"),
            selected_thread.GetFrameAtIndex(0).GetLineEntry().GetLine(),
        )
        self.expect(
            "process plugin packet send qC",
            substrs=[f"response: QC{stepped_tid:x}"],
        )

        # Wave A did not run and still reports its original breakpoint.
        self.assertEqual(lldb.eStopReasonBreakpoint, wave_a_thread.GetStopReason())
