from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase


SOURCE = "register_write.cu"


class TestNVGPURegisterWrite(NVGPUTestCaseBase):
    def test_register_writes(self):
        self.build()
        breakpoint = self.run_to_gpu_line(SOURCE, "// register write breakpoint")
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]

        # Round-trip each writable register class.
        self.write_register(thread, "R0", 0xDEAD)
        self.write_register(thread, "R3", 0xBEEF)

        # SP and FP are R1 and R2 under other names.
        for alias, register, value in (("SP", "R1", 0x5150), ("FP", "R2", 0x4650)):
            self.write_register(thread, alias, value)
            self.assertEqual(
                self.read_register(thread.GetFrameAtIndex(0), register),
                value,
                f"{register} after writing {alias}",
            )

        # Exercise the server-side composite RA write directly.
        self.write_register_behind_lldb(thread, "RA", 0x123456789ABCDEF0)

        # Write the value that P0 does not hold already.
        p0 = self.read_register(thread.GetFrameAtIndex(0), "P0")
        self.write_register(thread, "P0", p0 ^ 1)
        self.write_register(thread, "UR4", 0xCAFE)
        self.write_register(thread, "UP0", 1)
        self.write_register(thread, "UP1", 1)
        self.assertEqual(self.read_register(thread.GetFrameAtIndex(0), "UP0"), 1)

        # Reject writes to architectural and synthesized read-only registers.
        for name, value in (
            ("pc", 0),
            ("errorpc", 0),
            ("RZ", 5),
            ("URZ", 5),
            ("P7", 0),
            ("UP7", 0),
            ("warpSize", 8),
        ):
            self.expect(
                f"register write {name} {value}",
                error=True,
                substrs=["Failed to write register"],
            )

        # A write to a register that the function does not use fails.
        frame = thread.GetFrameAtIndex(0)
        unused = next(
            f"R{n}"
            for n in range(255)
            if frame.FindRegister(f"R{n}").GetValue() is None
        )
        self.expect(
            f"register write {unused} 1",
            error=True,
            substrs=["Failed to write register"],
        )

        # Warp-scoped writes must invalidate sibling-lane register caches.
        lane0 = self.select_gpu_thread((0,), (0,))
        lane1 = self.select_gpu_thread((0,), (1,))

        initial_ur4 = self.read_register(lane0.GetFrameAtIndex(0), "UR4")
        self.assertEqual(
            self.read_register(lane1.GetFrameAtIndex(0), "UR4"), initial_ur4
        )
        updated_ur4 = initial_ur4 ^ 0xFFFFFFFF

        self.write_register(lane0, "UR4", updated_ur4)
        self.assertEqual(
            self.read_register(lane1.GetFrameAtIndex(0), "UR4"), updated_ur4
        )

        initial_up0 = self.read_register(lane0.GetFrameAtIndex(0), "UP0")
        initial_up1 = self.read_register(lane0.GetFrameAtIndex(0), "UP1")
        self.assertEqual(
            self.read_register(lane1.GetFrameAtIndex(0), "UP0"), initial_up0
        )
        self.assertEqual(
            self.read_register(lane1.GetFrameAtIndex(0), "UP1"), initial_up1
        )
        updated_up0 = initial_up0 ^ 1
        updated_up1 = initial_up1 ^ 1

        self.write_register(lane0, "UP0", updated_up0)
        self.assertEqual(
            self.read_register(lane1.GetFrameAtIndex(0), "UP0"), updated_up0
        )
        self.write_register(lane0, "UP1", updated_up1)
        self.assertEqual(
            self.read_register(lane1.GetFrameAtIndex(0), "UP1"), updated_up1
        )
        self.assertEqual(
            self.read_register(lane1.GetFrameAtIndex(0), "UP0"), updated_up0
        )
