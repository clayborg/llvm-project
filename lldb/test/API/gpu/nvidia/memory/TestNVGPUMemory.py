import lldb
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase


class TestNVGPUMemory(NVGPUTestCaseBase):
    def _test_missing_tid_packets(self):
        """Memory packets for a thread-specific address space (6 is local)
        that name no thread return protocol errors. The write's error carries
        the server's reason."""
        self.assertRegex(self.send_gpu_packet("m0,1;address_space:6;"), "^E")
        response = self.send_gpu_packet("M0,1:00;address_space:6;")
        self.assertRegex(response, "^E[0-9a-f]{2};")
        self.assertIn(
            "address space 'local' requires a current CUDA thread",
            bytes.fromhex(response.partition(";")[2]).decode(),
        )

    def _test_unknown_tid_packets(self):
        """Memory packets that name a thread that does not exist return
        protocol errors too, and the write's error names the thread."""
        suffix = ";address_space:6;thread:ffffffff;"
        self.assertRegex(self.send_gpu_packet(f"m0,1{suffix}"), "^E")
        response = self.send_gpu_packet(f"M0,1:00{suffix}")
        self.assertRegex(response, "^E[0-9a-f]{2};")
        self.assertEqual(
            bytes.fromhex(response.partition(";")[2]).decode(),
            "Invalid thread ID 0xffffffff",
        )

    def run_to_gpu_stop(self, pointer: str) -> int:
        """Shared setup: run to the GPU stop at the kernel's fault, and return
        the address in `pointer`, a variable of main, read from the CPU frame
        before the kernel launches."""
        source = "memory.cu"
        _, _, thread, _ = self.run_to_cpu_line(
            source, "// big buffer filled", exe_name=self.build_shared("a.out")
        )
        address = thread.frame[0].FindVariable(pointer).GetValueAsAddress()
        # lldb-server sometimes learns of the fault only after the program has
        # run on to its exit, which ends the GPU process too.
        exit_breakpoint = self.cpu_target.BreakpointCreateByLocation(
            lldb.SBFileSpec(source), line_number(source, "// breakpoint before exit")
        )
        self.assertGreater(
            exit_breakpoint.GetNumLocations(), 0, "the breakpoint before the exit"
        )
        self.continue_cpu_and_wait_for_gpu_to_stop()
        self.select_gpu()
        return address

    def test_memory_at_gpu_stop(self):
        """Exercise the global / generic address spaces (and invalid-space
        handling) from a single stop at the GPU fault.

        These are combined into one test so we only run to the GPU stop once
        rather than repeating it for each case.
        """
        d_arr_addr = self.run_to_gpu_stop("d_arr")

        self._test_missing_tid_packets()
        self._test_unknown_tid_packets()
        self._test_malformed_write_packets(d_arr_addr)
        self._test_gpu_asserting(d_arr_addr)
        self._test_global_write_invalidates_caches()
        self._test_generic_write_roundtrip(d_arr_addr)
        self._test_invalid_space(d_arr_addr)

    def _test_malformed_write_packets(self, d_arr_addr):
        """An M packet rejects data beyond its declared one-byte length. The
        address space suffix (5 is global) follows the data, so the excess
        would otherwise hide it."""
        prefix = f"M{d_arr_addr:x},1:"
        suffix = ";address_space:5;"
        for data in ("0011", "00zz"):
            self.assertRegex(self.send_gpu_packet(f"{prefix}{data}{suffix}"), "^E")

    def _test_gpu_asserting(self, d_arr_addr):
        """We know when the GPU has asserted, and can read d_arr both ways."""
        if self.TraceOn():
            print(f"d_arr_addr: {d_arr_addr}")

        # This doesn't require a thread for reading.
        self.expect(
            f"memory read -p global {d_arr_addr} --format x --size 4 -c 16",
            substrs=[
                "0x00000000 0x00000001 0x00000002 0x00000003",
                "0x00000004 0x00000005 0x00000006 0x00000007",
                "0x00000008 0x00000009 0x0000000a 0x0000000b",
                "0x0000000c 0x0000000d 0x0000000e 0x0000000f",
            ],
        )

        # This requires a thread for reading.
        self.expect(
            f"memory read -p generic {d_arr_addr} --format x --size 4 -c 16",
            substrs=[
                "0x00000000 0x00000001 0x00000002 0x00000003",
                "0x00000004 0x00000005 0x00000006 0x00000007",
                "0x00000008 0x00000009 0x0000000a 0x0000000b",
                "0x0000000c 0x0000000d 0x0000000e 0x0000000f",
            ],
        )

    def _test_global_write_invalidates_caches(self):
        """A named global write invalidates cached memory and SBValues."""
        g_scalar = self.gpu_target.FindFirstGlobalVariable("g_scalar")
        self.assertTrue(g_scalar.IsValid(), "g_scalar global should be found")
        addr = g_scalar.GetLoadAddress()
        self.assertNotEqual(addr, lldb.LLDB_INVALID_ADDRESS)

        initial_value = 0x11110000
        new_value = 0x12345678
        self.assertEqual(g_scalar.GetValueAsUnsigned(), initial_value)

        # Prime the default-address-space memory cache.
        self.expect(
            f"memory read {addr:#x} --format x --size 4 -c 1",
            substrs=[f"{initial_value:#010x}"],
        )

        self.runCmd(f"memory write -p global {addr:#x} {new_value:#x} --size 4")

        # The unqualified read must not reuse the cached pre-write bytes.
        self.expect(
            f"memory read {addr:#x} --format x --size 4 -c 1",
            substrs=[f"{new_value:#010x}"],
        )

        # Recheck the same SBValue rather than looking the variable up again.
        self.assertEqual(g_scalar.GetValueAsUnsigned(), new_value)

    def _test_generic_write_roundtrip(self, d_arr_addr):
        """`memory write -p generic` writes through the (thread-specific)
        generic address space and reads back the same value."""
        # d_arr[0] holds the thread index 0.
        self.memory_roundtrip(
            d_arr_addr, "generic", 0, 0xCAFEF00D, self.gpu_process.GetSelectedThread()
        )

    def _test_invalid_space(self, d_arr_addr):
        """Writing to an unknown address space is rejected with a clear error."""
        self.expect(
            f"memory write -p bogus {d_arr_addr} 0x0 --size 4",
            error=True,
            substrs=["invalid address space"],
        )

    def test_read_larger_than_one_packet(self):
        """A read of global memory that is larger than one memory-read packet
        returns all of it, as `memory read -p global` of a large buffer asks
        for. The same read with no address space does."""
        # Memory is read at a GPU stop: the kernel's fault.
        address = self.run_to_gpu_stop("d_big")

        # What the program wrote, see memory.cu.
        size = 1 << 20
        expected = bytes(i % 251 for i in range(size))

        error = lldb.SBError()
        data = self.gpu_process.ReadMemory(address, size, error)
        self.assertSuccess(error, f"reading {size} bytes with no address space")
        self.assertEqual(len(data), size, "bytes read with no address space")
        self.assertTrue(data == expected, "the bytes read with no address space")

        data = self.read_gpu_memory(address, "global", size)
        self.assertEqual(len(data), size, "bytes read from the global space")
        self.assertTrue(data == expected, "the bytes read from the global space")

    # ------------------------------------------------------------------
    # Thread-specific address spaces (shared / local / param) and const.
    #
    # These break at the clean in-kernel breakpoint (before the fault) where
    # shared/local/param/global/const memory is live, discover the address of
    # a known variable, and round-trip it through `memory read/write -p`.
    # ------------------------------------------------------------------
    def test_memory_thread_specific_spaces(self):
        """Exercise the thread-specific address spaces (shared / local / param)
        and constant memory from a single stop at the in-kernel breakpoint.

        These are combined into one test so we only run to the clean in-kernel
        breakpoint once rather than repeating it for each address space.
        """
        breakpoint = self.run_to_gpu_line(
            "memory.cu", "// memory breakpoint", exe_name=self.build_shared("a.out")
        )
        # The kernel runs several blocks, and any of them can be the one that
        # stops. With one thread at the breakpoint, which is after the
        # kernel's __syncthreads(), every thread of its block has stored its
        # values.
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]
        block, _ = self.thread_coords(thread)

        self._test_shared_roundtrip(block)
        self._test_local_roundtrip(block)
        self._test_param_roundtrip(block)
        self._test_const_roundtrip()

    def _test_shared_roundtrip(self, block):
        """`memory write -p shared` round-trips a shared-memory element."""
        tid = 5
        thread = self.select_gpu_thread(block, (tid,))
        address = self.variable_address(thread.GetFrameAtIndex(0), f"s_array[{tid}]")
        # s_array[tid] == tid + 0x2000
        self.memory_roundtrip(address, "shared", tid + 0x2000, 0x2ABC, thread)

    def _test_local_roundtrip(self, block):
        """`memory write -p local` round-trips a local-memory element and stays
        isolated to the lane it was written in."""
        lane0 = self.select_gpu_thread(block, (0,))
        address = self.variable_address(lane0.GetFrameAtIndex(0), "local_arr[2]")
        # local_arr[2] == (tid << 8) | 2, which is 2 for lane 0.
        self.memory_roundtrip(address, "local", 2, 0x4321, lane0)

        # Lane 1's local_arr[2] is a separate copy and keeps its own value.
        lane1 = self.select_gpu_thread(block, (1,))
        self.assert_int_variable(lane1.GetFrameAtIndex(0), "local_arr[2]", (1 << 8) | 2)

    def _test_param_roundtrip(self, block):
        """`memory write -p param` round-trips a scalar kernel parameter."""
        thread = self.select_gpu_thread(block, (0,))
        address = self.variable_address(thread.GetFrameAtIndex(0), "param_scalar")
        self.memory_roundtrip(address, "param", 0x5555, 0x6666, thread)

    def _test_const_roundtrip(self):
        """`memory write -p const` round-trips a constant. Constant memory is
        read and written as global memory, which needs no thread."""
        c_scalar = self.gpu_target.FindFirstGlobalVariable("c_scalar")
        self.assertTrue(c_scalar.IsValid(), "c_scalar constant should be found")
        address = c_scalar.GetLoadAddress()
        self.assertNotEqual(address, lldb.LLDB_INVALID_ADDRESS)
        self.memory_roundtrip(address, "const", 0x22220000, 0x3333)
