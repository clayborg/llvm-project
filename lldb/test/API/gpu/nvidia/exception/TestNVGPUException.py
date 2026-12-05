"""
Test how a GPU exception or trap is reported, and what the program sees after
one.
"""

import lldb
from lldbsuite.test.decorators import expectedFailureAll
from lldbsuite.test.tools.gpu.nvgpu_decorators import (
    BREAKPOINT_HANDLES,
    skipUnlessNVGPU,
)
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase

SOURCE = "exception.cu"
EXE = "exception"


class TestNVGPUException(NVGPUTestCaseBase):
    @expectedFailureAll(
        "after a continue from a GPU exception, the program's CUDA calls "
        "report success, so the program never learns that its kernel failed"
    )
    def test_continue_after_a_fault_does_not_report_success(self):
        """After `continue` from the stop at a kernel's fault, the program is
        not told that its kernel succeeded. Without a debugger,
        cudaDeviceSynchronize returns cudaErrorIllegalAddress, which this
        program expects: it exits 1 only if the call returns cudaSuccess."""
        self.launch_and_wait_for_gpu_target(self.make_shared_target(EXE))
        self.wait_for_gpu_to_stop()
        self.assert_gpu_stop_reason(lldb.eStopReasonException)

        self.setAsync(True)
        self.assertSuccess(self.gpu_process.Continue(), "continue GPU process")
        status = self.wait_for_exit(self.cpu_process)
        self.assertNotEqual(
            status, 1, f"exit status; the program's output:\n{self.read_stdout()}"
        )

    def test_device_trap_stops_the_gpu(self):
        """A lane that runs `__trap()` reports SIGTRAP and can continue."""
        self.launch_and_wait_for_gpu_target(self.make_shared_target(EXE, args=["trap"]))
        # The kernel is the program's first CUDA call, so the trap follows the
        # GPU target at once. Resume the CPU if lldb-server holds it in a
        # target-sync stop without a matching GPU stop, so a missed trap lets
        # the program finish instead of timing out.
        self.wait_for_gpu_to_stop(keep_cpu_running=True)

        thread = self.find_some_thread(
            lambda thread: self.thread_coords(thread) == ((0, 0, 0), (5, 0, 0)),
            description="with threadIdx.x 5, the one that runs __trap()",
        )
        self.assert_sigtrap(thread)
        # With -G, nvcc compiles __trap() as CALL.ABS.NOINC __trap, a function
        # whose first instruction is BPT.TRAP 0x1, so frame 0 is __trap and the
        # kernel is its caller.
        kernel = "trap_in_one_thread()"
        functions = [frame.GetFunctionName() for frame in thread.frames]
        self.assertIn(kernel, functions, f"backtrace of {thread.GetName()}")
        self.assert_frame_at(
            thread.frames[functions.index(kernel)], kernel, SOURCE, "// trap"
        )
        self.continue_gpu_to_exit()

    def assert_sigtrap(self, thread):
        self.assert_stopped_by_signal(thread, "SIGTRAP")
        self.assertEqual(thread.GetStopDescription(256), "signal SIGTRAP")

    def test_continue_to_a_program_breakpoint(self):
        """A compiled-in `brkpt` reports SIGTRAP and can continue."""
        self.launch_and_wait_for_gpu_target(
            self.make_shared_target(EXE, args=["brkpt"])
        )
        self.wait_for_gpu_to_stop(keep_cpu_running=True)
        self.assert_sigtrap(self.assert_gpu_stop_reason(lldb.eStopReasonSignal))
        self.continue_gpu_to_exit()

    def test_breakpoint_outside_device_code(self):
        first = self.run_to_gpu_line(
            SOURCE,
            "if (threadIdx.x == 5)",
            target=self.make_shared_target(EXE, args=["trap"]),
        )
        self.assert_gpu_stop_at_breakpoint(first)
        invalid = self.gpu_target.BreakpointCreateByAddress(0x10)
        self.assertEqual(invalid.GetNumLocations(), 1)
        self.assertEqual(invalid.GetNumResolvedLocations(), 0)

        thread = self.continue_gpu_until_stop_reason(
            lldb.eStopReasonSignal, max_continues=1
        )
        self.assert_sigtrap(thread)
        self.assertEqual(invalid.GetHitCount(), 0)
        self.continue_gpu_to_exit(keep_breakpoints=True)

    def check_breakpoint_near_trap(self, marker, instruction_offset):
        breakpoint = self.run_to_gpu_line(
            SOURCE, marker, target=self.make_shared_target(EXE, args=["brkpt"])
        )
        threads = self.assert_gpu_stop_at_breakpoint(breakpoint)
        frame = threads[0].frame[0]
        instructions = list(frame.GetFunction().GetInstructions(self.gpu_target))
        (trap,) = (
            i
            for i, insn in enumerate(instructions)
            if insn.GetMnemonic(self.gpu_target) == "BPT.TRAP"
        )
        address = instructions[trap + instruction_offset].GetAddress()
        self.assertEqual(frame.GetPC(), address.GetLoadAddress(self.gpu_target))
        # The kernel runs one warp. Each of its 32 lanes hits the breakpoint.
        self.assertEqual(breakpoint.GetHitCount(), 32)
        self.continue_gpu_to_exit(keep_breakpoints=True)
        self.assertEqual(breakpoint.GetHitCount(), 32)

    def test_continue_to_breakpoint_on_trap(self):
        self.check_breakpoint_near_trap("// program breakpoint", 0)

    @skipUnlessNVGPU(BREAKPOINT_HANDLES)
    def test_continue_to_breakpoint_after_trap(self):
        self.check_breakpoint_near_trap("// after the program breakpoint", 1)
