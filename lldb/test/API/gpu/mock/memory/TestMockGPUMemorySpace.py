"""
Test Mock GPU memory space reading functionality via CLI and API.

Tests both the CLI command "memory read --space <space>" and the API using
SBProcessAddress.
"""

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil
from lldbsuite.test.tools.gpu.gpu_testcase import GpuTestCaseBase

GPU_INITIALIZE_BREAKPOINT = "// CPU BREAKPOINT"
SOURCE_FILE = "main.c"


class TestMockGPUMemorySpace(GpuTestCaseBase):

    NO_DEBUG_INFO_TESTCASE = True

    def setUp(self):
        """Test Mock GPU memory space reading"""
        super().setUp()
        self.build()
        self.source_spec = lldb.SBFileSpec(SOURCE_FILE, False)
        lldbutil.run_to_source_breakpoint(
            self, GPU_INITIALIZE_BREAKPOINT, self.source_spec
        )
        self.assertEqual(self.dbg.GetNumTargets(), 2, "There are two targets")
        self.assertTrue(self.cpu_process.IsValid(), "CPU process is valid")
        self.assertTrue(self.gpu_process.IsValid(), "GPU process is valid")
        self.mock_gpu_thread = self.gpu_process.GetThreadAtIndex(0)
        self.assertTrue(self.mock_gpu_thread.IsValid(), "Thread should be valid")

    def test_global_memory_space_read_succeeds(self):
        """Test reading from Global memory space returns expected data."""
        error = lldb.SBError()
        space_id = self.gpu_process.GetAddressSpaceID("Global", error)
        process_addr = lldb.SBProcessAddress(0x1000, space_id)
        bytes_data = self.gpu_process.ReadMemory(process_addr, 16, error)
        self.assertTrue(
            error.Success(),
            f"Global space API read should succeed: {error.GetCString()}",
        )
        self.assertEqual(
            bytes_data, b"1111111111111111", "Global space should return '1' bytes"
        )

    def test_thread_memory_space_fails_without_thread_context(self):
        """Test Thread memory space access fails when no thread is specified."""
        error = lldb.SBError()
        space_id = self.gpu_process.GetAddressSpaceID("Thread", error)
        process_addr = lldb.SBProcessAddress(0x1000, space_id)
        self.gpu_process.ReadMemory(process_addr, 16, error)
        self.assertFalse(error.Success(), "Thread space without thread should fail")
        self.assertEqual(
            'address space "Thread" is thread specific, but no thread was specified',
            error.GetCString(),
        )

    def test_thread_memory_space_read_succeeds_with_valid_thread(self):
        """Test reading from Thread memory space works when thread context is provided."""
        error = lldb.SBError()
        space_id = self.gpu_process.GetAddressSpaceID("Thread", error)
        process_addr = lldb.SBProcessAddress(0x1000, space_id, self.mock_gpu_thread)
        bytes_data = self.gpu_process.ReadMemory(process_addr, 16, error)
        self.assertTrue(
            error.Success(),
            f"Thread space with thread should succeed: {error.GetCString()}",
        )
        self.assertEqual(
            bytes_data, b"2222222222222222", "Thread space should return '2' bytes"
        )

    def test_memory_space_write(self):
        """Test that "memory write --space" writes the address space it names,
        and in "Thread" memory, the memory of the selected thread."""
        # "memory write" needs the GPU process stopped.
        if self.gpu_process.GetState() != lldb.eStateStopped:
            lldbutil.expect_state_changes(
                self, self.dbg.GetListener(), self.gpu_process, [lldb.eStateStopped]
            )
        self.select_gpu()
        self.runCmd("memory write --space Global --size 1 0x2000 0x61 0x62")
        self.runCmd("memory write --space Thread --size 1 0x2001 0x63")

        error = lldb.SBError()
        global_id = self.gpu_process.GetAddressSpaceID("Global", error)
        self.assertSuccess(error)
        thread_id = self.gpu_process.GetAddressSpaceID("Thread", error)
        self.assertSuccess(error)
        self.assertEqual(
            self.gpu_process.ReadMemory(
                lldb.SBProcessAddress(0x2000, global_id), 4, error
            ),
            b"ab11",
        )
        self.assertSuccess(error)
        self.assertEqual(
            self.gpu_process.ReadMemory(
                lldb.SBProcessAddress(0x2000, thread_id, self.mock_gpu_thread),
                4,
                error,
            ),
            b"2c22",
        )
        self.assertSuccess(error)

    def test_invalid_memory_space_name_is_rejected(self):
        """Test that invalid memory space names are properly rejected."""
        error = lldb.SBError()
        self.gpu_process.GetAddressSpaceID("Invalid", error)
        self.assertFalse(error.Success(), "Invalid address space should fail")
        self.assertIn('invalid address space "Invalid"', error.GetCString())

    def test_pointee_address_space_is_reported(self):
        """Test that the server marks the address space pointers point into."""
        self.select_gpu()
        self.expect(
            "process plugin packet send jAddressSpacesInfo",
            substrs=[
                '{"is_pointee_default":true,"is_thread_specific":false,'
                '"name":"Global","space_id":1}',
                '{"is_thread_specific":true,"name":"Thread","space_id":2}',
            ],
        )

    def test_pointee_address_space_from_type(self):
        """Test that a pointer's pointee is read in the address space its type
        names, else in the address space the process marks for pointers."""

        # The GPU target's types can't name an address space, so make the
        # pointer types in the CPU target.
        def pointer_type(qualifier):
            value = self.cpu_target.EvaluateExpression(f"({qualifier} int *)0")
            self.assertSuccess(value.GetError(), f"({qualifier} int *)0")
            return value.GetType()

        # Values read "Thread" memory in their thread once the GPU process is
        # stopped.
        if self.gpu_process.GetState() != lldb.eStateStopped:
            lldbutil.expect_state_changes(
                self, self.dbg.GetListener(), self.gpu_process, [lldb.eStateStopped]
            )

        # A value in the GPU thread's frame, to make pointers in its context.
        register = self.mock_gpu_thread.GetFrameAtIndex(0).FindRegister("R0")
        self.assertTrue(register.IsValid(), "GPU register R0")

        def read_pointee(qualifier, address):
            data = lldb.SBData.CreateDataFromUInt64Array(
                lldb.eByteOrderLittle, 8, [address]
            )
            pointer = register.CreateValueFromData(
                "pointer", data, pointer_type(qualifier)
            )
            return pointer.Dereference()

        thread_space = "__attribute__((address_space(2)))"
        error = lldb.SBError()
        for qualifier, expected in [
            ("", b"1111"),
            ("__attribute__((address_space(1)))", b"1111"),
            (thread_space, b"2222"),
        ]:
            pointee = read_pointee(qualifier, 0x1000)
            self.assertSuccess(pointee.GetError(), f"*({qualifier} int *)0x1000")
            self.assertEqual(
                pointee.GetData().ReadRawData(error, 0, 4),
                expected,
                f"*({qualifier} int *)0x1000",
            )

        # 0 is a null pointer in the address space pointers point into, but a
        # valid address in "Thread" memory.
        self.assertIn("parent is NULL", read_pointee("", 0).GetError().GetCString())
        pointee = read_pointee(thread_space, 0)
        self.assertSuccess(pointee.GetError(), f"*({thread_space} int *)0")
        self.assertEqual(pointee.GetData().ReadRawData(error, 0, 4), b"2222")

    def test_cpu_process_rejects_gpu_memory_space_operations(self):
        """Test that CPU processes reject GPU memory space API calls."""
        error = lldb.SBError()
        self.cpu_process.GetAddressSpaceID("Global", error)
        self.assertFalse(
            error.Success(), "CPU process should reject address space API calls"
        )
        self.assertIn("process doesn't support address spaces", error.GetCString())
