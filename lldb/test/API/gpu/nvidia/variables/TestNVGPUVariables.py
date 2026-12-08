"""
Test reading and writing the variables of a stopped GPU thread.

Register-backed and global variables round-trip through `expr`. Shared and
param memory are written through `memory write`, and shared, local and param
variables through their SBValue, because expressions do not carry device
address spaces.
"""

import lldb
from lldbsuite.test.decorators import expectedFailureAll
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase

SOURCE = "variables.cu"

# Values the kernel stores, mirrored here for assertions.
REG_SCALAR_BASE = 0x1000  # reg_scalar = tid + 0x1000
G_SCALAR = 0x11110000
C_SCALAR = 0x22220000


class TestNVGPUVariables(NVGPUTestCaseBase):
    def global_index(self, thread: lldb.SBThread) -> int:
        """The thread's index in the grid, which the program computes as
        `index`."""
        (block_x, _, _), (thread_x, _, _) = self.thread_coords(thread)
        block_dim = self.read_vec3_register(thread.GetFrameAtIndex(0), "blockDim")
        return block_x * block_dim[0] + thread_x

    def test_register_variables_in_every_function(self):
        """Variables in PTX registers read correctly in every function. The
        cubin maps each function's PTX registers to SASS registers in a block of
        its own, and the functions here reuse the same PTX register names."""
        triple_breakpoint = self.run_to_gpu_line(
            SOURCE,
            "// breakpoint in triple",
            exe_name=self.build_shared("a.out"),
        )
        accumulate_breakpoint = self.gpu_breakpoint(
            SOURCE, "// breakpoint in accumulate"
        )

        thread = self.assert_gpu_stop_at_breakpoint(triple_breakpoint)[0]
        frame = thread.GetFrameAtIndex(0)
        self.assert_frame_at(frame, "triple(int)", SOURCE, "// breakpoint in triple")
        index = self.global_index(thread)
        self.assert_int_variable(frame, "value", index)
        self.assert_int_variable(frame, "tripled", 3 * index)

        triple_breakpoint.SetEnabled(False)
        thread = self.continue_gpu_until_breakpoint(accumulate_breakpoint)[0]
        frame = thread.GetFrameAtIndex(0)
        self.assert_frame_at(
            frame, "accumulate(int*)", SOURCE, "// breakpoint in accumulate"
        )
        index = self.global_index(thread)
        self.assert_int_variable(frame, "index", index)
        self.assert_int_variable(frame, "total", 3 * index + 10)

        self.continue_gpu_to_exit()

    def test_register_variables_below_an_inlined_frame(self):
        """With a thread stopped in a function that nvcc inlined, variables
        in PTX registers read correctly in every frame. The inlined function
        and the function it is inlined into are two frames that read the
        registers of one, so a frame below them has a different index among
        the frames than among the register contexts that the unwinder
        makes."""
        target = self.make_shared_target("a.out")
        breakpoint = self.run_to_gpu_breakpoint(
            target, target.BreakpointCreateByName("twice")
        )
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]
        self.assertEqual(
            [frame.GetFunctionName() for frame in thread.frames],
            ["twice(int)", "triple(int)", "accumulate(int*)"],
            f"frames of {thread.GetName()}",
        )
        inlined, caller, kernel = thread.frames
        # Only the kernel's frame has a frame index that differs from its
        # concrete frame index, and only if triple is a frame of its own
        # between it and the inlined frame.
        self.assertTrue(inlined.IsInlined(), f"{inlined} is inlined")
        self.assertFalse(caller.IsInlined(), f"{caller} is inlined")
        self.assert_frame_at(kernel, "accumulate(int*)", SOURCE, "// call of triple")

        index = self.global_index(thread)
        self.assert_int_variable(inlined, "value", index)
        self.assert_int_variable(caller, "value", index)
        self.assert_int_variable(kernel, "index", index)

        self.continue_gpu_to_exit()

    @expectedFailureAll("expressions cannot read a variable that is in local memory")
    def test_expressions_read_local_memory_variables(self):
        """Expressions, which `p` and `expr` evaluate, read a variable that is
        in a thread's local memory, such as an array, as `frame variable`
        does."""
        breakpoint = self.run_to_gpu_line(
            SOURCE,
            "// breakpoint in accumulate",
            exe_name=self.build_shared("a.out"),
        )
        frame = self.assert_gpu_stop_at_breakpoint(breakpoint)[0].GetFrameAtIndex(0)
        self.assert_int_variable(frame, "steps[2]", 3)
        for expression, expected in (("steps[2]", 3), ("steps[0] + steps[3]", 5)):
            self.assertEqual(
                self.evaluate_expression(frame, expression).GetValueAsSigned(),
                expected,
                expression,
            )
        self.continue_gpu_to_exit()

    @expectedFailureAll(
        "expressions cannot assign a variable in local, shared or param memory"
    )
    def test_expressions_assign_memory_variables(self):
        """An expression assigns a variable in the thread's local, shared or
        parameter memory, as `frame variable` shows afterwards."""
        breakpoint = self.run_to_gpu_line(
            SOURCE, "// gpu breakpoint", exe_name=self.build_shared("a.out")
        )
        frame = self.assert_gpu_stop_at_breakpoint(breakpoint)[0].GetFrameAtIndex(0)
        # Try every variable, so that a failure names each one that an
        # expression could not assign.
        failed = {}
        for name in ("shared_scalar", "local_scalar", "param_scalar"):
            error = frame.EvaluateExpression(f"{name} = 0x1357").GetError()
            if error.Fail():
                failed[name] = error.GetCString()
            elif self.read_int_variable(frame, name) != 0x1357:
                failed[name] = "the variable kept its value"
        self.assertEqual(failed, {})
        self.continue_gpu_to_exit()

    def test_frame_variable_shows_assigned_value(self):
        """`frame variable` shows the value that an expression assigned to a
        variable that lives in a register."""
        breakpoint = self.run_to_gpu_line(
            SOURCE, "// gpu breakpoint", exe_name=self.build_shared("a.out")
        )
        frame = self.assert_gpu_stop_at_breakpoint(breakpoint)[0].GetFrameAtIndex(0)
        # lldb keeps the value it reads here.
        self.assertNotEqual(self.read_int_variable(frame, "reg_scalar"), 0x7ABC)
        self.evaluate_expression(frame, "reg_scalar = 0x7abc")
        self.assert_int_variable(frame, "reg_scalar", 0x7ABC)
        self.continue_gpu_to_exit()

    @expectedFailureAll("a variable that lives in two registers is not written")
    def test_expressions_assign_64_bit_variables(self):
        """An expression assigns a 64-bit variable, which lives in two
        registers."""
        breakpoint = self.run_to_gpu_line(
            SOURCE, "// gpu breakpoint", exe_name=self.build_shared("a.out")
        )
        frame = self.assert_gpu_stop_at_breakpoint(breakpoint)[0].GetFrameAtIndex(0)
        self.assertNotEqual(self.read_float_variable(frame, "reg_double"), 9.25)
        self.evaluate_expression(frame, "reg_double = 9.25")
        value = self.evaluate_expression(frame, "reg_double")
        self.assertEqual(self.value_as_float(value, "reg_double"), 9.25)
        self.continue_gpu_to_exit()

    def test_variables_at_gpu_breakpoint(self):
        """Exercise the variable round-trips from a single stop at the GPU
        breakpoint, and check that the kernel then uses the values written: to
        a register or to local memory in the lane they were written in only,
        and to shared, global and constant memory. It does not use a value
        written to its parameter."""
        self.run_to_cpu_line(
            SOURCE,
            "// before kernel launch",
            exe_name=self.build_shared("a.out"),
        )
        breakpoint = self.gpu_breakpoint(SOURCE, "// gpu breakpoint")
        self.continue_cpu_and_wait_for_gpu_to_stop()
        self.assert_gpu_stop_at_breakpoint(breakpoint)
        self.select_gpu()

        self._test_roundtrip_register_backed()
        self._test_roundtrip_global()
        self._test_roundtrip_memory()
        self._test_sbvalue_writes()
        self._test_read_const()
        self._test_write_const()

        self.continue_gpu_to_exit()
        # The program prints what the kernel stored after the breakpoint. For
        # a register and for local memory, that is the last value written in
        # lane 0, and lane 1's own.
        self.assert_stdout_contains(
            f"reg_scalar: 0x1234 {REG_SCALAR_BASE + 1:#x}",
            "local_scalar: 0x2468 0x3001",
            "shared_scalar: 0x2468",
            "g_scalar: 0x12345678",
            "c_scalar: 0x33330000",
            # The kernel copied its parameter into a register when it started,
            # so it does not see the value written to parameter memory.
            "param_scalar: 0x5555",
        )

    def _test_roundtrip_register_backed(self):
        """Round-trip a register-backed scalar through expr."""
        frame = self.select_gpu_thread((0,), (0,)).GetFrameAtIndex(0)

        self.assertEqual(
            self.evaluate_expression(frame, "reg_scalar").GetValueAsUnsigned(),
            REG_SCALAR_BASE,
        )
        self.expr_roundtrip(frame, "reg_scalar", 0x7ABC)
        self.expr_roundtrip(frame, "reg_scalar", 0x1234)

    def _test_roundtrip_global(self):
        """Round-trip a file-scope __device__ global through expr."""
        frame = self.select_gpu_thread((0,), (0,)).GetFrameAtIndex(0)

        self.assertEqual(
            self.evaluate_expression(frame, "g_scalar").GetValueAsUnsigned(), G_SCALAR
        )
        self.expr_roundtrip(frame, "g_scalar", 0x12345678)

    def _test_roundtrip_memory(self):
        """A write with `memory write` to the memory of a shared or a param
        variable shows in the variable, whose value lldb had read before."""
        thread = self.select_gpu_thread((0,), (0,))
        frame = thread.GetFrameAtIndex(0)
        for name, space, initial_value, new_value in (
            ("shared_scalar", "shared", 0x2000, 0x3456789A),
            ("param_scalar", "param", 0x5555, 0x456789AB),
        ):
            self.assert_int_variable(frame, name, initial_value)
            address = self.variable_address(frame, name)
            self.memory_roundtrip(address, space, initial_value, new_value, thread)
            self.assert_int_variable(frame, name, new_value)

    def _test_sbvalue_writes(self):
        """A variable's SBValue writes to the address space that the variable
        is in, as an IDE's "set variable" does. SetValueFromCString and
        SetData take separate paths."""
        frame = self.select_gpu_thread((0,), (0,)).GetFrameAtIndex(0)
        error = lldb.SBError()
        for name in ("shared_scalar", "local_scalar", "param_scalar"):
            value = frame.FindVariable(name)
            value.SetValueFromCString("0x1357", error)
            self.assertSuccess(error, f"SetValueFromCString on {name}")
            self.assert_int_variable(frame, name, 0x1357)
            data = lldb.SBData.CreateDataFromUInt32Array(
                self.gpu_process.GetByteOrder(), 4, [0x2468]
            )
            value.SetData(data, error)
            self.assertSuccess(error, f"SetData on {name}")
            self.assert_int_variable(frame, name, 0x2468)

    def _test_read_const(self):
        """A __constant__ global reads back its known value through expr."""
        frame = self.select_gpu_thread((0,), (0,)).GetFrameAtIndex(0)

        self.assertEqual(
            self.evaluate_expression(frame, "c_scalar").GetValueAsUnsigned(), C_SCALAR
        )

    def _test_write_const(self):
        """A __constant__ global's memory is written with `memory write`."""
        frame = self.select_gpu_thread((0,), (0,)).GetFrameAtIndex(0)
        address = self.variable_address(frame, "c_scalar")
        self.memory_roundtrip(address, "const", C_SCALAR, 0x33330000)

    def run_to_scale(self) -> lldb.SBThread:
        """Run to the breakpoint in Scaler::scale, which scale_all calls on an
        object in its thread's local memory, and return a thread there."""
        breakpoint = self.run_to_gpu_line(
            SOURCE,
            "// breakpoint in scale",
            exe_name=self.build_shared("a.out"),
        )
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]
        self.assert_frame_at(
            thread.GetFrameAtIndex(0),
            "Scaler::scale(int) const",
            SOURCE,
            "// breakpoint in scale",
        )
        # The object reads correctly by its name in the caller's frame.
        self.assert_int_variable(thread.GetFrameAtIndex(1), "scaler.factor", 2)
        return thread

    @expectedFailureAll(
        "`frame variable` reads what a const pointer such as `this` points to "
        "in global memory, not in generic memory, so it cannot read a member "
        "of an object in the thread's local memory"
    )
    def test_frame_variable_reads_members_through_this(self):
        """In a device member function, `frame variable this->factor` reads a
        member of the object that the function was called on."""
        frame = self.run_to_scale().GetFrameAtIndex(0)
        self.assert_int_variable(frame, "this->factor", 2)
        self.continue_gpu_to_exit()

    @expectedFailureAll(
        "expressions cannot use `this` in a device member function: lldb "
        "reports \"invalid use of 'this' outside of a non-static member "
        'function"'
    )
    def test_expressions_read_members_through_this(self):
        """In a device member function, expressions, which `p` and `expr`
        evaluate, read the object's members through `this` and by their
        names, as they do in a host member function. The object is in the
        thread's local memory, so this also needs expressions to read
        memory through a generic pointer, which they cannot do yet."""
        thread = self.run_to_scale()
        frame = thread.GetFrameAtIndex(0)
        index = self.global_index(thread)
        for expression, expected in (
            ("this->factor", 2),
            ("factor * value", 2 * index),
        ):
            self.assertEqual(
                self.evaluate_expression(frame, expression).GetValueAsSigned(),
                expected,
                expression,
            )
        self.continue_gpu_to_exit()

    @expectedFailureAll(
        "lldb lists a device global in a namespace under its qualified name, "
        "but a lookup by that name does not find it"
    )
    def test_global_variable_in_a_namespace(self):
        """A device global in a namespace reads by its qualified name, as
        `target variable physics::gravity` names it."""
        self.run_to_gpu_line(
            SOURCE, "// gpu breakpoint", exe_name=self.build_shared("a.out")
        )
        value = self.gpu_target.FindFirstGlobalVariable("physics::gravity")
        self.assertSuccess(value.GetError(), "physics::gravity")
        self.assertEqual(value.GetValueAsSigned(), 9, "physics::gravity")
        self.continue_gpu_to_exit()
