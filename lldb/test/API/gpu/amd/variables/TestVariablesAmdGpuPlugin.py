"""
Variable tests for the AMDGPU plugin.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from amdgpu_testcase import *
from textwrap import dedent
from lldbsuite.test.decorators import *

SOURCE = "variables.hip"
NUM_THREADS = 32


class VariablesAmdGpuTestCase(AmdGpuTestCaseBase):
    def run_to_first_gpu_breakpoint(self):
        """Helper to run to common gpu breakpoint"""
        self.build()

        gpu_threads = self.run_to_gpu_breakpoint(SOURCE, "// GPU BREAKPOINT")
        self.assertNotEqual(None, gpu_threads, "GPU should be stopped at breakpoint")
        self.assertEqual(
            len(gpu_threads),
            NUM_THREADS,
            f"Expected {NUM_THREADS} threads to be stopped",
        )
        self.select_gpu()
        return gpu_threads

    def check_variable(self, thread, name, expected_values):
        """Helper to check the value of a thread local variable."""
        if isinstance(expected_values, str):
            expected_values = [expected_values]
        self.gpu_process.SetSelectedThread(thread)
        self.expect(
            f"frame variable --flat --show-all-children {name}",
            substrs=expected_values,
        )

    def test_private(self):
        """Test reading from the thread private variables."""
        # Note that the kernel is launched with NUM_THREADS threads and one block.
        gpu_threads = self.run_to_first_gpu_breakpoint()
        lane_0, lane_1 = gpu_threads[0], gpu_threads[1]

        # The thread_scalar value is computed as threadIdx.x * 2.
        self.check_variable(lane_0, "thread_scalar", "thread_scalar = 0")
        self.check_variable(lane_1, "thread_scalar", "thread_scalar = 2")

        # The thread_array value is computed as thread_array[i] = threadIdx.x + i.
        self.check_variable(
            lane_0,
            "thread_array",
            [
                "thread_array[0] = 0",
                "thread_array[1] = 1",
                "thread_array[2] = 2",
                "thread_array[3] = 3",
            ],
        )
        self.check_variable(
            lane_1,
            "thread_array",
            [
                "thread_array[0] = 1",
                "thread_array[1] = 2",
                "thread_array[2] = 3",
                "thread_array[3] = 4",
            ],
        )

        # The thread_struct value is computed as (threadIdx.x * 10, threadIdx.x * 20).
        self.check_variable(
            lane_0, "thread_struct", ["thread_struct.x = 0", "thread_struct.y = 0"]
        )
        self.check_variable(
            lane_1, "thread_struct", ["thread_struct.x = 10", "thread_struct.y = 20"]
        )

    def test_shared(self):
        """Test reading from the shared variables."""
        # Note that the kernel is launched with NUM_THREADS threads and one block.
        gpu_threads = self.run_to_first_gpu_breakpoint()
        lane_0 = gpu_threads[0]

        # The shared_scalar value is computed as blockIdx.x + 1000.
        self.check_variable(lane_0, "shared_scalar", "shared_scalar = 1000")

        # The shared_array value is computed as shared_array[threadIdx.x] = threadIdx.x.
        self.check_variable(
            lane_0,
            "shared_array",
            [f"shared_array[{i}] = {i}" for i in range(NUM_THREADS)],
        )

        # The shared_struct value is computed as (blockIdx.x + 100, blockIdx.x + 200).
        self.check_variable(
            lane_0, "shared_struct", ["shared_struct.x = 100", "shared_struct.y = 200"]
        )

    def test_global(self):
        """Test reading from the device global variables."""
        # Note that the kernel is launched with NUM_THREADS threads and one block.
        gpu_threads = self.run_to_first_gpu_breakpoint()
        lane_0 = gpu_threads[0]

        # The g_scalar value is initialized to 100.
        self.check_variable(lane_0, "g_scalar", "g_scalar = 100")

        # The g_array value is initialized to {10, 20, 30, 40}.
        self.check_variable(
            lane_0,
            "g_array",
            [
                "g_array[0] = 10",
                "g_array[1] = 20",
                "g_array[2] = 30",
                "g_array[3] = 40",
            ],
        )

        # The g_struct value is initialized to (50,  60).
        self.check_variable(lane_0, "g_struct", ["g_struct.x = 50", "g_struct.y = 60"])

    def test_global_copy(self):
        """Test reading from the device global variables copied to locals."""
        # Note that the kernel is launched with NUM_THREADS threads and one block.
        gpu_threads = self.run_to_first_gpu_breakpoint()
        lane_0, lane_1 = gpu_threads[0], gpu_threads[1]

        # The global_scalar_value is initialized to g_scalar (100).
        self.check_variable(lane_0, "global_scalar_value", "global_scalar_value = 100")

        # The global_array_value is initialized to g_array[threadIdx.x % 4] (10, 20, 30, 40).
        self.check_variable(lane_0, "global_array_value", "global_array_value = 10")
        self.check_variable(lane_1, "global_array_value", "global_array_value = 20")

        # The global_struct_value is initialized to g_struct.
        self.check_variable(
            lane_0,
            "global_struct_value",
            ["global_struct_value.x = 50", "global_struct_value.y = 60"],
        )

    def test_null_pointers(self):
        """Check qualified pointers and nulls on a nonzero lane."""
        thread = self.run_to_first_gpu_breakpoint()[1]
        self.gpu_process.SetSelectedThread(thread)
        check_null_pointers(self, thread.GetFrameAtIndex(0), lane=1)

    def test_pointers(self):
        """Test reading memory through pointers into each address space."""
        gpu_threads = self.run_to_first_gpu_breakpoint()
        lane_1 = gpu_threads[1]

        # output points to hipMalloc'd global memory filled with 5000 + i.
        self.check_variable(lane_1, "*output", "*(output) = 5000")
        self.check_variable(lane_1, "output[1]", "= 5001")

        # thread_ptr points to this lane's thread_array[2] in private memory.
        self.check_variable(lane_1, "*thread_ptr", "*(thread_ptr) = 3")

        # shared_ptr points to shared_array[5] in shared memory.
        self.check_variable(lane_1, "*shared_ptr", "*(shared_ptr) = 5")

        # Private and shared memory aren't host memory: a plain read of a
        # pointer's generic address fails instead of returning zeros.
        frame = lane_1.GetFrameAtIndex(0)
        for pointer in ["thread_ptr", "shared_ptr"]:
            address = frame.FindVariable(pointer).GetValueAsUnsigned()
            self.expect(f"memory read -s 4 -c 1 {address:#x}", error=True)

        # &x points into the address space x is in, at x's address there, and
        # a cast of it still points to x.
        error = lldb.SBError()
        uchar_ptr = self.gpu_target.GetBasicType(
            lldb.eBasicTypeUnsignedChar
        ).GetPointerType()
        for array, index, space_name, expected in [
            ("thread_array", 2, "private_lane", 3),
            ("shared_array", 5, "local", 5),
        ]:
            space = self.gpu_process.GetAddressSpaceID(space_name, error)
            self.assertSuccess(error, f"{space_name} address space")
            element = frame.FindVariable(array).GetChildAtIndex(index)
            address = element.AddressOf()
            self.assertSuccess(address.GetError(), f"&{array}[{index}]")
            self.assertEqual(
                address.GetTypeName(),
                f"__attribute__((address_space({space}))) int *",
                f"&{array}[{index}]",
            )
            self.assertEqual(
                address.GetValueAsUnsigned(),
                element.GetLoadAddress(),
                f"&{array}[{index}]",
            )
            self.assertEqual(
                address.Dereference().GetValueAsSigned(),
                expected,
                f"*&{array}[{index}]",
            )
            # *&x's type already names x's address space; &*&x is &x.
            address_again = address.Dereference().AddressOf()
            self.assertSuccess(address_again.GetError(), f"&*&{array}[{index}]")
            self.assertEqual(
                address_again.GetTypeName(),
                address.GetTypeName(),
                f"&*&{array}[{index}]",
            )
            self.assertEqual(
                address_again.GetValueAsUnsigned(),
                address.GetValueAsUnsigned(),
                f"&*&{array}[{index}]",
            )
            cast = address.Cast(uchar_ptr)
            self.assertEqual(
                cast.GetTypeName(),
                f"__attribute__((address_space({space}))) unsigned char *",
                f"(uchar *)&{array}[{index}]",
            )
            pointee = cast.Dereference()
            self.assertSuccess(pointee.GetError(), f"*(uchar *)&{array}[{index}]")
            self.assertEqual(
                pointee.GetValueAsUnsigned(), expected, f"*(uchar *)&{array}[{index}]"
            )
            # A reference into x's address space is as narrow as a pointer
            # there, and reads x.
            reference_type = address.GetType().GetPointeeType().GetReferenceType()
            self.assertEqual(reference_type.GetByteSize(), 4, reference_type.GetName())
            reference = element.CreateValueFromData(
                "reference",
                lldb.SBData.CreateDataFromUInt32Array(
                    lldb.eByteOrderLittle, 8, [element.GetLoadAddress()]
                ),
                reference_type,
            )
            referent = reference.Dereference()
            self.assertSuccess(referent.GetError(), f"reference to {array}[{index}]")
            self.assertEqual(
                referent.GetValueAsSigned(),
                expected,
                f"reference to {array}[{index}]",
            )

        # Dereferencing &x reads x.
        self.check_variable(lane_1, "*&thread_array[2]", "*(&[2]) = 3")
        self.check_variable(lane_1, "*&shared_array[5]", "*(&[5]) = 5")
        self.check_variable(lane_1, "(&thread_struct)->y", "&thread_struct->y = 20")
        # output is stored in private memory and points to global memory.
        self.check_variable(lane_1, "**&output", "*(*(&output)) = 5000")

        # Dereferencing a null pointer is an error, not a read of address 0.
        self.check_variable(lane_1, "*null_ptr", "*(null_ptr) = <parent is NULL>")
        self.check_variable(
            lane_1, "null_struct->y", "null_struct->y = <parent is NULL>"
        )

    def test_strings(self):
        """Test reading strings in private and shared memory, directly and
        through pointers."""
        gpu_threads = self.run_to_first_gpu_breakpoint()
        frame = gpu_threads[1].GetFrameAtIndex(0)
        for name, expected in [
            ("thread_str", '"bcdefgh"'),
            ("shared_str", '"ABCDEFG"'),
            ("thread_str_ptr", '"bcdefgh"'),
            ("shared_str_ptr", '"ABCDEFG"'),
        ]:
            self.assertEqual(frame.FindVariable(name).GetSummary(), expected, name)

        # Expressions in the CPU target need it stopped.
        self.stop_cpu_if_running(self.dbg.GetListener())
        cpu_target = self.cpu_target

        # Through pointers whose type names the string's address space. The
        # GPU target's types can't name an address space, so make the pointer
        # types in the CPU target.
        for name, qualifier, expected in [
            ("thread_str", "__attribute__((address_space(5)))", '"bcdefgh"'),
            ("shared_str", "__attribute__((address_space(3)))", '"ABCDEFG"'),
        ]:
            pointer_type = cpu_target.EvaluateExpression(f"({qualifier} char *)0")
            self.assertSuccess(pointer_type.GetError(), f"({qualifier} char *)0")
            data = lldb.SBData.CreateDataFromUInt64Array(
                lldb.eByteOrderLittle, 8, [frame.FindVariable(name).GetLoadAddress()]
            )
            pointer = frame.FindVariable("tid").CreateValueFromData(
                "pointer", data, pointer_type.GetType()
            )
            self.assertEqual(
                pointer.GetSummary(), expected, f"({qualifier} char *){name}"
            )
