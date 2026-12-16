"""
Test NVGPU stack unwinding in various scenarios.
"""

import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase


class TestNVGPUUnwind(NVGPUTestCaseBase):
    def continue_to_next_stop(self, stop_reason):
        """Resume until thread 0 stops for `stop_reason`, then reselect the GPU target.

        Thread 0 is pinned because check_backtrace reads thread 0.
        Each scenario below needs the GPU to reach its next breakpoint, so the
        current stop is never the one wanted here. Bounded by the base helper so
        a GPU that never gets there fails instead of hanging.
        """
        self.continue_gpu_until_stop_reason(stop_reason, thread_index=0)
        self.select_gpu()

    def check_backtrace(self, test_name, expected_frames):
        """Verify that the backtrace contains the expected frames.

        expected_frames: list of (func_name, file_name, expected_line) tuples
        """
        thread = self.gpu_process.thread[0]

        self.assertGreaterEqual(
            thread.GetNumFrames(),
            len(expected_frames),
            f"{test_name}: Expected at least {len(expected_frames)} frames",
        )

        for i, (expected_func, expected_file, expected_line) in enumerate(expected_frames):
            frame = thread.GetFrameAtIndex(i)
            self.assertIsNotNone(frame, f"{test_name}: Frame {i} should exist")

            # Skip validation for frames without debug info
            if expected_func is None:
                continue

            actual_func = frame.GetFunctionName()
            self.assertIsNotNone(
                actual_func,
                f"{test_name}: Frame {i} function name is None",
            )
            self.assertIn(
                expected_func,
                actual_func,
                f"{test_name}: Frame {i} expected '{expected_func}', got '{actual_func}'",
            )

            if expected_file:
                actual_file = frame.GetLineEntry().GetFileSpec().GetFilename()
                self.assertEqual(
                    expected_file,
                    actual_file,
                    f"{test_name}: Frame {i} file mismatch",
                )

            if expected_line is not None:
                actual_line = frame.GetLineEntry().GetLine()
                self.assertEqual(
                    expected_line,
                    actual_line,
                    f"{test_name}: Frame {i} expected line {expected_line}, got {actual_line}",
                )

        # Verify backtrace terminates properly
        self.assertLess(thread.GetNumFrames(), 20, f"{test_name}: Too many frames")

    def stop_at_first_instruction(self, function_name):
        """Run until GPU thread 0 stops at the first instruction of
        `function_name`, before its prologue has run, and return the thread."""
        exe = self.build_shared("a.out")
        self.runCmd(f"file {exe}")
        self.runCmd(f"b {line_number('unwind.cu', '// cpu breakpoint')}")
        self.runCmd("r")

        # The CPU stops after cudaDeviceReset(), which created the GPU target.
        self.assertIsNotNone(self.gpu_target, "GPU target should exist")
        self.select_gpu()
        # The cubin loads when the kernel launches, so the breakpoint may still
        # be pending.
        lldbutil.run_break_set_by_symbol(
            self, function_name, extra_options="-K false", num_expected_locations=-2
        )

        self.continue_cpu_and_wait_for_gpu_to_stop()
        self.select_gpu()
        thread = self.assert_gpu_stop_reason(lldb.eStopReasonBreakpoint, thread_index=0)

        frame = thread.GetFrameAtIndex(0)
        function_start = frame.GetFunction().GetStartAddress()
        self.assertEqual(
            frame.GetPC(),
            function_start.GetLoadAddress(self.gpu_target),
            f"Frame 0 should be at the first instruction of {function_name}",
        )
        return thread

    def test_unwinding(self):
        """Test NVGPU stack unwinding in various scenarios."""
        exe = self.build_shared("a.out")
        self.runCmd(f"file {exe}")
        source = "unwind.cu"
        cpu_bp_line = line_number(source, "// cpu breakpoint")
        gpu_bp_line = line_number(source, "// gpu breakpoint")
        exit_bp_line = line_number(source, "// breakpoint before exit")

        self.runCmd(f"b {gpu_bp_line}")
        self.runCmd(f"b {cpu_bp_line}")
        self.runCmd(f"b {exit_bp_line}")
        self.runCmd("r")

        # Wait for first GPU breakpoint to be hit
        self.continue_cpu_and_wait_for_gpu_to_stop()

        # Verify GPU target was created
        self.assertEqual(self.dbg.GetNumTargets(), 2)

        self.select_gpu()
        # The first GPU stop is the breakpoint itself; confirm it rather than resume.
        self.assert_gpu_stop_reason(lldb.eStopReasonBreakpoint, thread_index=0)

        expected_frames = [
            ("breakpoint", "unwind.cu", line_number(source, "// gpu breakpoint, frame_breakpoint")),
            ("level3", "unwind.cu", line_number(source, "// frame_level3")),
            ("level2", "unwind.cu", line_number(source, "// frame_level2")),
            ("level1", "unwind.cu", line_number(source, "// frame_level1")),
            ("level0", "unwind.cu", line_number(source, "// frame_level0")),
            ("unwind_test_kernel", "unwind.cu", line_number(source, "// frame_kernel_test1")),
        ]
        self.check_backtrace("test_unwind_no_arguments", expected_frames)

        # Verify RA register is composite of R20/R21 (while we're here)
        frame = self.gpu_process.thread[0].frame[0]
        ra_reg = frame.FindRegister("RA")
        self.assertTrue(ra_reg.IsValid())
        self.assertEqual(ra_reg.GetByteSize(), 8)

        r20_reg = frame.FindRegister("R20")
        r21_reg = frame.FindRegister("R21")
        self.assertTrue(r20_reg.IsValid())
        self.assertTrue(r21_reg.IsValid())

        ra_value = ra_reg.GetValueAsUnsigned()
        r20_value = r20_reg.GetValueAsUnsigned()
        r21_value = r21_reg.GetValueAsUnsigned()
        expected_ra = r20_value | (r21_value << 32)
        self.assertEqual(ra_value, expected_ra)

        # Test 2: Unwind with arguments
        self.continue_to_next_stop(lldb.eStopReasonBreakpoint)

        expected_frames = [
            ("breakpoint", "unwind.cu", line_number(source, "// gpu breakpoint, frame_breakpoint")),
            ("level3_with_arguments", "unwind.cu", line_number(source, "// frame_level3_with_arguments")),
            ("level2_with_arguments", "unwind.cu", line_number(source, "// frame_level2_with_arguments")),
            ("level1_with_arguments", "unwind.cu", line_number(source, "// frame_level1_with_arguments")),
            ("level0_with_arguments", "unwind.cu", line_number(source, "// frame_level0_with_arguments")),
            ("unwind_test_kernel", "unwind.cu", line_number(source, "// frame_kernel_test2")),
        ]
        self.check_backtrace("test_unwind_with_arguments", expected_frames)

        # Test 3: Unwind with divergent control flow
        self.continue_to_next_stop(lldb.eStopReasonBreakpoint)

        # fmt: off
        expected_frames = [
            ("breakpoint", "unwind.cu", line_number(source, "// gpu breakpoint, frame_breakpoint")),
            ("level3_with_divergent_control_flow", "unwind.cu", line_number(source, "// frame_level3_with_divergent_control_flow")),
            ("level2_with_divergent_control_flow", "unwind.cu", line_number(source, "// frame_level2_with_divergent_control_flow")),
            ("level1_with_divergent_control_flow", "unwind.cu", line_number(source, "// frame_level1_with_divergent_control_flow")),
            ("level0_with_divergent_control_flow", "unwind.cu", line_number(source, "// frame_level0_with_divergent_control_flow")),
            ("unwind_test_kernel", "unwind.cu", line_number(source, "// frame_kernel_test3")),
        ]
        # fmt: on
        self.check_backtrace("test_unwind_divergent_control_flow", expected_frames)

        # Test 4: Unwind with null function pointer (no breakpoint - hits fault directly)
        # Note: This must be the last test because it hits a fault and stops the process
        self.continue_to_next_stop(lldb.eStopReasonException)

        expected_frames = [
            (None, None, None),  # Invalid address (no debug info)
            ("call_function", "unwind.cu", line_number(source, "// frame_call_function")),
            ("level3_null_call", "unwind.cu", line_number(source, "// frame_level3_null_call")),
            ("level2_null_call", "unwind.cu", line_number(source, "// frame_level2_null_call")),
            ("level1_null_call", "unwind.cu", line_number(source, "// frame_level1_null_call")),
            ("level0_null_call", "unwind.cu", line_number(source, "// frame_level0_null_call")),
            ("unwind_test_kernel", "unwind.cu", line_number(source, "// frame_kernel_test4")),
        ]
        self.check_backtrace("test_unwind_null_function_ptr", expected_frames)

    def test_unwind_at_function_entry(self):
        """Test unwinding from the first instruction of a device function."""
        self.stop_at_first_instruction("breakpoint")

        source = "unwind.cu"
        # fmt: off
        expected_frames = [
            ("breakpoint", "unwind.cu", None),
            ("level3", "unwind.cu", line_number(source, "// frame_level3")),
            ("level2", "unwind.cu", line_number(source, "// frame_level2")),
            ("level1", "unwind.cu", line_number(source, "// frame_level1")),
            ("level0", "unwind.cu", line_number(source, "// frame_level0")),
            ("unwind_test_kernel", "unwind.cu", line_number(source, "// frame_kernel_test1")),
        ]
        # fmt: on
        self.check_backtrace("test_unwind_at_function_entry", expected_frames)

    def test_write_return_address_saved_by_a_callee(self):
        """The pc of a frame two levels up is its return address, which a
        callee saved in the thread's local memory. A write to it goes where a
        read of it comes from."""
        breakpoint = self.run_to_gpu_line(
            "unwind.cu", "// gpu breakpoint", exe_name=self.build_shared("a.out")
        )
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]

        pc = thread.GetFrameAtIndex(2).FindRegister("pc")
        original = pc.GetValueAsUnsigned()
        # Change a bit in each half of the address, then restore it.
        for value in ((original ^ (1 << 32)) + 8, original):
            self.assertTrue(
                pc.SetValueFromCString(f"{value:#x}"),
                f"writing {value:#x} to the pc of frame 2",
            )
            self.assertEqual(
                thread.GetFrameAtIndex(2).FindRegister("pc").GetValueAsUnsigned(),
                value,
                "pc of frame 2",
            )

    def test_write_return_address_in_ra(self):
        """The pc of the frame one level up is the return address of the
        innermost function, which is still in RA. A write to it changes both
        registers of RA, R20 and R21."""
        breakpoint = self.run_to_gpu_line(
            "unwind.cu", "// gpu breakpoint", exe_name=self.build_shared("a.out")
        )
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]

        pc = thread.GetFrameAtIndex(1).FindRegister("pc")
        # Change a bit in each half of the address.
        value = (pc.GetValueAsUnsigned() ^ (1 << 32)) + 8
        self.assertTrue(
            pc.SetValueFromCString(f"{value:#x}"),
            f"writing {value:#x} to the pc of frame 1",
        )
        self.assertEqual(
            thread.GetFrameAtIndex(1).FindRegister("pc").GetValueAsUnsigned(),
            value,
            "pc of frame 1",
        )
        self.assertEqual(self.read_register(thread.GetFrameAtIndex(0), "RA"), value)

    def test_stack_pointer_in_an_outer_frame(self):
        """In an outer frame, R1, the stack pointer, is the CFA of the frame's
        callee. LLDB computes it, so a write to it fails and leaves the
        innermost frame's stack pointer unchanged."""
        breakpoint = self.run_to_gpu_line(
            "unwind.cu", "// gpu breakpoint", exe_name=self.build_shared("a.out")
        )
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]

        sp = self.read_register(thread.GetFrameAtIndex(0), "R1")
        r1 = thread.GetFrameAtIndex(1).FindRegister("R1")
        self.assertEqual(
            r1.GetValueAsUnsigned(), thread.GetFrameAtIndex(0).GetCFA(), "R1 of frame 1"
        )
        self.assertFalse(r1.SetValueFromCString("0x1234"), "writing R1 of frame 1")
        self.assertEqual(self.read_register(thread.GetFrameAtIndex(0), "R1"), sp)

    def test_unwind_at_kernel_entry(self):
        """Test that a kernel stopped at its first instruction has no caller.

        The kernel's prologue has not loaded R1 yet and nothing has written RA,
        so neither can be used to find a caller.
        """
        thread = self.stop_at_first_instruction("unwind_test_kernel")
        self.assertEqual(
            thread.GetNumFrames(), 1, "A kernel's first instruction has no caller"
        )

    def test_thread_return_is_refused(self):
        """Test that popping a frame fails and changes no register, because a
        lane's PC cannot be written."""
        breakpoint = self.run_to_gpu_line(
            "unwind.cu", "// gpu breakpoint", exe_name=self.build_shared("a.out")
        )
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]

        def registers():
            frame = thread.GetFrameAtIndex(0)
            return [self.read_register(frame, name) for name in ("pc", "SP", "RA")]

        before = registers()
        error = thread.ReturnFromFrame(thread.GetFrameAtIndex(0), lldb.SBValue())
        self.assertFailure(error, "Could not reset register values.")
        self.assertEqual(registers(), before)
