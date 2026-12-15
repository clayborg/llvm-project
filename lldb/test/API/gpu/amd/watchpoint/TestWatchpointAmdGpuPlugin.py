"""
Watchpoint tests for the AMDGPU plugin.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from amdgpu_testcase import *

SOURCE = "watchpoint.hip"
INT_SIZE = 4
# Indexes of the buffer elements that watchpoint.hip accesses.
WRITTEN = 0
READ = 1024
LANES = 3072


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

    def watch(self, addr, read=False, write=lldb.eWatchpointWriteTypeAlways):
        options = lldb.SBWatchpointOptions()
        options.SetWatchpointTypeRead(read)
        options.SetWatchpointTypeWrite(write)
        error = lldb.SBError()
        watchpoint = self.gpu_target.WatchpointCreateByAddress(
            addr, INT_SIZE, options, error
        )
        self.assertSuccess(error, "create watchpoint")
        return watchpoint

    def continue_gpu(self):
        listener = self.dbg.GetListener()
        self.dbg.SetSelectedTarget(self.gpu_target)
        self.assertSuccess(self.gpu_process.Continue(), "continue GPU process")
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning, lldb.eStateStopped]
        )

    def continue_gpu_to_watchpoint(self, watchpoint):
        """Continue the GPU until it stops at the watchpoint. Check that the
        active lanes of the wave report the hit, and its inactive lanes don't,
        and return the lanes that report it."""
        self.continue_gpu()
        threads = [
            thread
            for thread in self.gpu_process.threads
            if thread.GetStopReason() == lldb.eStopReasonWatchpoint
        ]
        self.assertGreater(len(threads), 0, "a thread should report the hit")
        for thread in threads:
            self.assertEqual(thread.GetStopReasonDataAtIndex(0), watchpoint.GetID())
        wave = threads[0].GetSIMD()
        active_lanes = [
            thread.GetLaneID()
            for thread in self.gpu_process.threads
            if thread.GetSIMD() == wave and thread.IsActive()
        ]
        lanes = [thread.GetLaneID() for thread in threads]
        self.assertEqual(sorted(lanes), sorted(active_lanes))
        return threads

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

        # Only lane 0 runs the writes, so only its thread reports the hit.
        threads = self.continue_gpu_to_watchpoint(watchpoint)
        self.assertEqual([thread.GetLaneID() for thread in threads], [0])
        self.assertEqual(self.read_int(addr), 10)
        self.assertEqual(watchpoint.GetHitCount(), 1)
        self.assertIn("watch_kernel", threads[0].GetFrameAtIndex(0).GetFunctionName())

        threads = self.continue_gpu_to_watchpoint(watchpoint)
        self.assertEqual([thread.GetLaneID() for thread in threads], [0])
        self.assertEqual(self.read_int(addr), 30)
        self.assertEqual(watchpoint.GetHitCount(), 2)

    def test_read_watchpoint(self):
        """A read watchpoint on device memory stops the GPU after a read."""
        buf = self.run_to_first_write()
        watchpoint = self.watch(
            buf + READ * INT_SIZE,
            read=True,
            write=lldb.eWatchpointWriteTypeDisabled,
        )
        self.continue_gpu_to_watchpoint(watchpoint)
        self.assertEqual(watchpoint.GetHitCount(), 1)

    def test_read_write_watchpoint(self):
        """A read and write watchpoint stops the GPU after a write too."""
        buf = self.run_to_first_write()
        addr = buf + WRITTEN * INT_SIZE
        watchpoint = self.watch(addr, read=True)
        self.continue_gpu_to_watchpoint(watchpoint)
        self.assertEqual(self.read_int(addr), 10)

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

    def test_whole_wave_write(self):
        """When every lane of a wave writes its own element, every lane reports
        the hit: the GPU doesn't say which lane wrote the watched element."""
        buf = self.run_to_first_write()
        addr = buf + (LANES + 5) * INT_SIZE
        watchpoint = self.watch(addr, write=lldb.eWatchpointWriteTypeOnModify)
        threads = self.continue_gpu_to_watchpoint(watchpoint)
        self.assertIn(5, [thread.GetLaneID() for thread in threads])
        self.assertEqual(len(threads), self.get_wave_size())
        self.assertEqual(self.read_int(addr), 5)
        # The value changed once, so LLDB counts the other lanes' reports as
        # false alarms.
        self.assertEqual(watchpoint.GetHitCount(), 1)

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
        options = lldb.SBWatchpointOptions()
        options.SetWatchpointTypeWrite(lldb.eWatchpointWriteTypeAlways)
        watchpoint = self.gpu_target.WatchpointCreateByAddress(
            buf + num_slots * 64, INT_SIZE, options, error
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
