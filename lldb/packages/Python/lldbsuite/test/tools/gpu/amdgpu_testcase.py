from lldbsuite.test.tools.gpu.gpu_testcase import GpuTestCaseBase
import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.lldbtest import line_number
from typing import List


def check_null_pointers(test, frame, lane):
    """Check generic null and 32-bit local/private pointers in a GPU frame."""
    thread = frame.GetThread()
    process = thread.GetProcess()
    target = process.GetTarget()
    test.assertEqual(target.GetAddressByteSize(), 8)
    error = lldb.SBError()
    generic = frame.FindVariable("tid").CreateValueFromData(
        "null_pointer",
        lldb.SBData.CreateDataFromUInt64Array(target.GetByteOrder(), 8, [0]),
        target.GetBasicType(lldb.eBasicTypeInt).GetPointerType(),
    )
    test.assertIn("parent is NULL", str(generic.Dereference().GetError()))

    for array, index, space, expected in [
        ("thread_array", 2, "private_lane", lane + 2),
        ("shared_array", 5, "local", 5),
    ]:
        element = frame.FindVariable(array).GetChildAtIndex(index)
        pointer_type = element.AddressOf().GetType()
        space_id = process.GetAddressSpaceID(space, error)
        test.assertSuccess(error, space)
        test.assertEqual(pointer_type.GetByteSize(), 4, space)
        test.assertIn(f"address_space({space_id})", pointer_type.GetName())
        offset = element.GetLoadAddress()
        test.assertGreater(offset, 0)
        test.assertLess(offset, 0xFFFFFFFF)

        # Offset zero is valid, but its contents depend on the stack layout.
        zero = process.ReadMemory(lldb.SBProcessAddress(0, space_id, thread), 4, error)
        test.assertSuccess(error, space)
        test.assertEqual(len(zero), 4)
        for address in (0, offset, 0xFFFFFFFF):
            data = lldb.SBData.CreateDataFromUInt32Array(
                target.GetByteOrder(), target.GetAddressByteSize(), [address]
            )
            pointer = element.CreateValueFromData("pointer", data, pointer_type)
            test.assertSuccess(pointer.GetError(), space)
            pointee = pointer.Dereference()
            if address == 0xFFFFFFFF:
                test.assertIn("parent is NULL", str(pointee.GetError()), space)
            else:
                test.assertSuccess(pointee.GetError(), f"{space} offset {address:#x}")
                if address == 0:
                    test.assertEqual(pointee.GetData().ReadRawData(error, 0, 4), zero)
                    test.assertSuccess(error, space)
                else:
                    test.assertEqual(pointee.GetValueAsSigned(), expected, space)


class AmdGpuTestCaseBase(GpuTestCaseBase):
    """
    Class that should be used by all python AMDGPU tests.
    """

    NO_DEBUG_INFO_TESTCASE = True

    def get_wave_size(self) -> int:
        """Return the number of lanes in a wave on the GPU being debugged.

        The EXEC mask holds exactly one bit per lane, so the width of the
        "exec" register is the wave size.

        TODO: read the warpSize built-in instead once that is possible.
        """
        frame = self.gpu_process.GetThreadAtIndex(0).GetFrameAtIndex(0)
        exec_reg = frame.FindRegister("exec")
        self.assertTrue(exec_reg.IsValid(), "GPU frame should have an exec register")
        return exec_reg.GetByteSize() * 8

    def continue_to_gpu_target_creation(self):
        """Continues the process until the GPU target is created."""
        # Need to run these commands asynchronously to be able to switch targets.
        self.setAsync(True)
        listener = self.dbg.GetListener()

        # Continue the CPU process until stop.
        self.runCmd("c")
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateRunning, lldb.eStateStopped]
        )
        self.assertEqual(self.dbg.GetNumTargets(), 2, "There should be two targets")

    def launch_to_gpu_target(self):
        """Launch to the first loader stop, where we can set GPU breakpoints."""
        target = lldbutil.run_to_breakpoint_make_target(self)
        launch_info = target.GetLaunchInfo()
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        process = target.Launch(launch_info, error)
        self.assertSuccess(error, "launch")
        self.assertTrue(process.IsValid(), "CPU process should be valid")
        self.assertTrue(self.gpu_target, "GPU target should be created")
        self.assertTrue(self.gpu_process.IsValid(), "GPU process should be valid")

    def run_to_gpu_breakpoint(
        self, source: str, gpu_bkpt_pattern: str
    ) -> List[lldb.SBThread]:
        """Launch and resume each process separately until the GPU breakpoint."""
        self.launch_to_gpu_target()
        gpu_bkpt_id = self.set_gpu_source_breakpoint(source, gpu_bkpt_pattern)

        return self.continue_to_gpu_breakpoint(gpu_bkpt_id)

    def set_gpu_source_breakpoint(self, source: str, gpu_bkpt_pattern: str) -> int:
        """Set a breakpoint on the gpu target. Returns the breakpoint id."""
        # Switch to the GPU target so we can set a breakpoint.
        self.assertTrue(self.gpu_target.IsValid())
        self.select_gpu()

        # Set a breakpoint in the GPU source.
        # This might not yet resolve to a location so use -2 to not check
        # for the number of locations.
        line = line_number(source, gpu_bkpt_pattern)
        return lldbutil.run_break_set_by_file_and_line(
            self, source, line, num_expected_locations=-2, loc_exact=False
        )

    def resume_independently(self) -> lldb.SBListener:
        """Start the GPU first and check that the CPU stays stopped."""
        self.runCmd("settings set target-group.sync-enabled disabled")
        self.setAsync(True)
        listener = self.dbg.GetListener()

        self.select_gpu()
        self.runCmd("c")
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning]
        )
        self.assertState(self.cpu_process.GetState(), lldb.eStateStopped)

        self.select_cpu()
        self.runCmd("c")
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateRunning]
        )
        return listener

    def continue_to_gpu_stop(self):
        """Resume each process separately and wait for a GPU stop."""
        listener = self.resume_independently()
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateStopped]
        )

    def continue_to_gpu_breakpoint(self, gpu_bkpt_id: int) -> List[lldb.SBThread]:
        """Resume each process separately and find the lanes at the breakpoint."""
        self.continue_to_gpu_stop()
        return lldbutil.get_threads_stopped_at_breakpoint_id(
            self.gpu_process, gpu_bkpt_id
        )

    def continue_gpu_to_exit(self):
        """Continue only the GPU and check that both processes exit cleanly."""
        listener = self.dbg.GetListener()
        self.assertState(self.cpu_process.GetState(), lldb.eStateRunning)
        self.assertSuccess(self.gpu_process.Continue())
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning, lldb.eStateExited]
        )
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateExited]
        )
        self.assertEqual(self.cpu_process.GetExitStatus(), 0)
        self.assertEqual(self.gpu_process.GetExitStatus(), 0)

    def stop_cpu_if_running(self, listener: lldb.SBListener):
        if self.cpu_process.GetState() != lldb.eStateRunning:
            return

        error = self.cpu_process.Stop()
        self.assertSuccess(error, "interrupt CPU process")
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateStopped]
        )

    def prepare_for_gpu_step(self) -> lldb.SBListener:
        """Enable async handling, stop the CPU, and select the GPU target."""
        self.setAsync(True)
        listener = self.dbg.GetListener()
        self.stop_cpu_if_running(listener)
        self.dbg.SetSelectedTarget(self.gpu_target)
        return listener

    def continue_gpu_to_breakpoint(self, gpu_bkpt_id: int) -> List[lldb.SBThread]:
        """Continue the GPU process until it hits the requested breakpoint."""
        self.setAsync(True)
        listener = self.dbg.GetListener()
        self.stop_cpu_if_running(listener)

        self.dbg.SetSelectedTarget(self.gpu_target)
        error = self.gpu_process.Continue()
        self.assertSuccess(error, "continue GPU process")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        return lldbutil.get_threads_stopped_at_breakpoint_id(
            self.gpu_process, gpu_bkpt_id
        )

    def step_over_gpu_thread(self, thread: lldb.SBThread, expected_line: int):
        """Step over one GPU thread and verify that the step plan completes."""
        listener = self.prepare_for_gpu_step()

        self.assertTrue(self.gpu_process.SetSelectedThread(thread), "select GPU thread")
        thread_id = thread.GetThreadID()
        before_pc = thread.GetFrameAtIndex(0).GetPC()

        error = lldb.SBError()
        thread.StepOver(lldb.eOnlyDuringStepping, error)
        self.assertSuccess(error, "step over GPU thread")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )

        selected_thread = self.gpu_process.GetSelectedThread()
        self.assertEqual(thread_id, selected_thread.GetThreadID())
        self.assertEqual(lldb.eStopReasonPlanComplete, selected_thread.GetStopReason())
        self.assertNotEqual(before_pc, selected_thread.GetFrameAtIndex(0).GetPC())
        self.assertEqual(
            expected_line, selected_thread.GetFrameAtIndex(0).GetLineEntry().GetLine()
        )

    def continue_to_gpu_source_breakpoint(
        self, source: str, gpu_bkpt_pattern: str
    ) -> List[lldb.SBThread]:
        """
        Sets a gpu breakpoint set by source regex gpu_bkpt_pattern, continues the process, and deletes the breakpoint again.
        Otherwise the same as `continue_to_gpu_breakpoint`.
        Inspired by lldbutil.continue_to_source_breakpoint.
        """
        gpu_bkpt_id = self.set_gpu_source_breakpoint(source, gpu_bkpt_pattern)
        gpu_threads = self.continue_to_gpu_breakpoint(gpu_bkpt_id)
        self.gpu_target.BreakpointDelete(gpu_bkpt_id)

        return gpu_threads
