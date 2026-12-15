"""
Watchpoint tests for the AMDGPU plugin.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from amdgpu_testcase import *

SOURCE = "watchpoint.hip"
INT_SIZE = 4
# Indexes of the buffer elements that watchpoint.hip writes.
WRITTEN = 0
LANE5 = 1024
LANES = 2048


class WatchpointAmdGpuTestCase(AmdGpuTestCaseBase):
    def run_to_first_write(self):
        """Stop the GPU before the kernel's first write and return the address
        of the kernel's buffer."""
        self.build()
        threads = self.run_to_gpu_breakpoint(SOURCE, "// break here")
        self.assertGreater(len(threads), 0, "GPU breakpoint should be hit")
        self.prepare_for_gpu_step()
        buf = threads[0].GetFrameAtIndex(0).FindVariable("buf")
        self.assertSuccess(buf.GetError())
        return buf.GetValueAsUnsigned()

    def create_watchpoint(self, addr, read, write):
        options = lldb.SBWatchpointOptions()
        options.SetWatchpointTypeRead(read)
        options.SetWatchpointTypeWrite(write)
        error = lldb.SBError()
        watchpoint = self.gpu_target.WatchpointCreateByAddress(
            addr, INT_SIZE, options, error
        )
        return watchpoint, error

    def watch(self, addr):
        """Watch writes to the int at addr."""
        watchpoint, error = self.create_watchpoint(
            addr, read=False, write=lldb.eWatchpointWriteTypeAlways
        )
        self.assertSuccess(error, "create watchpoint")
        return watchpoint

    def wait_for_gpu_stop(self):
        lldbutil.expect_state_changes(
            self,
            self.dbg.GetListener(),
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )

    def get_reporting_thread(self, watchpoint):
        """Return the thread that reports the watchpoint hit. The kernel runs
        one wave, and one lane of a wave reports its hit."""
        threads = [
            thread
            for thread in self.gpu_process.threads
            if thread.GetStopReason() == lldb.eStopReasonWatchpoint
        ]
        self.assertEqual(len(threads), 1, "one lane should report the hit")
        self.assertEqual(threads[0].GetStopReasonDataAtIndex(0), watchpoint.GetID())
        return threads[0]

    def continue_gpu_to_watchpoint(self, watchpoint):
        self.assertSuccess(self.gpu_process.Continue(), "continue GPU process")
        self.wait_for_gpu_stop()
        return self.get_reporting_thread(watchpoint)

    def read_int(self, addr):
        error = lldb.SBError()
        value = self.gpu_process.ReadUnsignedFromMemory(addr, INT_SIZE, error)
        self.assertSuccess(error, "read GPU memory")
        return value

    def test_write_watchpoint(self):
        """A write watchpoint on device memory stops the GPU after each
        write."""
        buf = self.run_to_first_write()
        addr = buf + WRITTEN * INT_SIZE
        watchpoint = self.watch(addr)

        thread = self.continue_gpu_to_watchpoint(watchpoint)
        self.assertEqual(thread.GetLaneID(), 0)
        self.assertEqual(self.read_int(addr), 10)
        self.assertEqual(watchpoint.GetHitCount(), 1)
        self.assertIn("watch_kernel", thread.GetFrameAtIndex(0).GetFunctionName())

        thread = self.continue_gpu_to_watchpoint(watchpoint)
        self.assertEqual(thread.GetLaneID(), 0)
        self.assertEqual(self.read_int(addr), 30)
        self.assertEqual(watchpoint.GetHitCount(), 2)

    def test_read_watchpoints_unsupported(self):
        """Read and read/write watchpoints can't be created: a GPU watchpoint
        covers a block of memory, and a read changes no value that tells a read
        of the watched bytes from a read of the rest of the block."""
        buf = self.run_to_first_write()
        for write in [
            lldb.eWatchpointWriteTypeDisabled,
            lldb.eWatchpointWriteTypeAlways,
        ]:
            watchpoint, error = self.create_watchpoint(buf, read=True, write=write)
            self.assertTrue(error.Fail(), "a read watchpoint should fail")
            self.assertFalse(watchpoint.IsValid())

    def test_watch_device_global(self):
        """'watchpoint set variable' watches a __device__ global, and an atomic
        add to it stops the GPU."""
        self.run_to_first_write()
        self.expect(
            "watchpoint set variable g_counter",
            substrs=["Watchpoint created", "size = 4", "type = m"],
        )
        watchpoint = self.gpu_target.GetWatchpointAtIndex(0)
        self.continue_gpu_to_watchpoint(watchpoint)
        self.assertEqual(self.read_int(watchpoint.GetWatchAddress()), 1)
        self.assertEqual(watchpoint.GetHitCount(), 1)

    def test_adjacent_globals(self):
        """A write to g_b stops at the watchpoint on g_b, although the
        watchpoint on g_a next to it triggers too."""
        self.run_to_first_write()
        self.expect("watchpoint set variable g_a", substrs=["Watchpoint created"])
        self.expect("watchpoint set variable g_b", substrs=["Watchpoint created"])
        watch_a = self.gpu_target.GetWatchpointAtIndex(0)
        watch_b = self.gpu_target.GetWatchpointAtIndex(1)
        self.assertEqual(
            watch_a.GetWatchAddress() // 64,
            watch_b.GetWatchAddress() // 64,
            "g_a and g_b should share a 64-byte block",
        )

        self.continue_gpu_to_watchpoint(watch_b)
        self.assertEqual(self.read_int(watch_b.GetWatchAddress()), 7)
        self.assertEqual(watch_a.GetHitCount(), 0)
        self.assertEqual(watch_b.GetHitCount(), 1)

    def test_divergent_write(self):
        """A write by one lane of a wave stops the wave before its other lanes
        are active again, so that lane reports the hit."""
        buf = self.run_to_first_write()
        addr = buf + LANE5 * INT_SIZE
        watchpoint = self.watch(addr)
        thread = self.continue_gpu_to_watchpoint(watchpoint)
        self.assertEqual(thread.GetLaneID(), 5)
        self.assertEqual(self.read_int(addr), 55)

    def test_whole_wave_write(self):
        """When every lane of a wave writes its own element, the first active
        lane reports the hit once: the GPU doesn't say which lane wrote the
        watched element."""
        buf = self.run_to_first_write()
        addr = buf + (LANES + 5) * INT_SIZE
        watchpoint = self.watch(addr)
        thread = self.continue_gpu_to_watchpoint(watchpoint)
        self.assertEqual(thread.GetLaneID(), 0)
        self.assertEqual(self.read_int(addr), 5)
        self.assertEqual(watchpoint.GetHitCount(), 1)

    def test_divergent_write_after_lane_resume(self):
        """After a resume of one lane, that lane reports a hit of its wave,
        even when another lane made the write: LLDB ignores a stop reported by
        a thread that it didn't let run."""
        buf = self.run_to_first_write()
        addr = buf + LANE5 * INT_SIZE
        watchpoint = self.watch(addr)
        lane = next(t for t in self.gpu_process.threads if t.GetLaneID() == 7)
        self.runCmd(f"thread continue {lane.GetIndexID()}")
        self.wait_for_gpu_stop()
        self.assertEqual(self.get_reporting_thread(watchpoint).GetLaneID(), 7)
        self.assertEqual(self.read_int(addr), 55)

    def test_watchpoint_slots(self):
        """The GPU target reports its watchpoint slots and fails to set one
        watchpoint too many."""
        buf = self.run_to_first_write()
        error = lldb.SBError()
        num_slots = self.gpu_process.GetNumSupportedHardwareWatchpoints(error)
        self.assertSuccess(error)
        self.assertGreater(num_slots, 0)
        self.expect(
            "watchpoint list",
            substrs=["Number of supported hardware watchpoints: %d" % num_slots],
        )

        for i in range(num_slots):
            self.watch(buf + i * 64)
        watchpoint, error = self.create_watchpoint(
            buf + num_slots * 64, read=False, write=lldb.eWatchpointWriteTypeAlways
        )
        self.assertTrue(error.Fail(), "one watchpoint too many should fail")
        self.assertFalse(watchpoint.IsValid())

    def test_delete_watchpoint(self):
        """A deleted watchpoint doesn't stop the GPU."""
        buf = self.run_to_first_write()
        watchpoint = self.watch(buf + WRITTEN * INT_SIZE)
        self.assertTrue(self.gpu_target.DeleteWatchpoint(watchpoint.GetID()))

        bkpt_id = self.set_gpu_source_breakpoint(SOURCE, "// break after the writes")
        threads = self.continue_gpu_to_breakpoint(bkpt_id)
        self.assertGreater(len(threads), 0, "GPU should stop at the breakpoint")
