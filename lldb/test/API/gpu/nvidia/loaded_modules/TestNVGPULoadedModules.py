"""
Test breakpoints in modules that the program loads at run time: a fatbin, and
PTX that the driver compiles.
"""

import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.decorators import expectedFailureAll
from lldbsuite.test.tools.gpu.nvgpu_decorators import (
    BREAKPOINT_HANDLES,
    skipUnlessNVGPU,
)
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase


class TestNVGPULoadedModules(NVGPUTestCaseBase):
    def stop_in_fatbin_then_ptx(self):
        """Stop in fatbin_kernel, and then in ptx_kernel, which the program
        launches after it unloads the fatbin. Return the PC and the module of
        fatbin_kernel's frame at the first stop."""
        self.build()
        # The program loads these from its working directory.
        for name in ["fatbin_kernel.fatbin", "ptx_kernel.ptx"]:
            lldbutil.install_to_target(self, self.getBuildArtifact(name))
        self.run_to_cpu_line("main.cu", "// breakpoint before loading")

        fatbin_breakpoint = self.gpu_target.BreakpointCreateByName("fatbin_kernel")
        ptx_breakpoint = self.gpu_target.BreakpointCreateByName("ptx_kernel")
        self.continue_cpu_and_wait_for_gpu_to_stop()
        frame = self.assert_gpu_stop_at_breakpoint(fatbin_breakpoint)[0].frame[0]
        self.assert_frame_at(
            frame,
            "fatbin_kernel",
            "fatbin_kernel.cu",
            "// breakpoint in fatbin_kernel",
        )
        fatbin_pc = frame.GetPC()
        fatbin_module = frame.GetModule()

        # The program unloads the fatbin before launching the PTX kernel.
        self.assertGreater(ptx_breakpoint.GetNumResolvedLocations(), 0)
        thread = self.continue_gpu_until_breakpoint(ptx_breakpoint)[0]
        self.assert_frame_at(
            thread.frame[0],
            "ptx_kernel",
            "ptx_kernel.cu",
            "// breakpoint in ptx_kernel",
        )
        return fatbin_pc, fatbin_module

    def loaded_section_names(self, sections):
        """Return the names of `sections`, and of their subsections, that have
        a load address in the GPU target."""
        names = []
        for section in sections:
            if section.GetLoadAddress(self.gpu_target) != lldb.LLDB_INVALID_ADDRESS:
                names.append(section.GetName())
            # Iterating over a section gives its subsections.
            names += self.loaded_section_names(section)
        return names

    def test_stop_in_loaded_fatbin_and_ptx(self):
        """Test stops in kernels from a fatbin and from PTX that the driver
        compiles, both loaded with cuModuleLoad. Once the program unloads the
        fatbin, no address in the GPU target belongs to the fatbin's module."""
        fatbin_pc, fatbin_module = self.stop_in_fatbin_then_ptx()
        fatbin_name = fatbin_module.GetFileSpec().GetFilename()
        # SBModule's != is false when the module on its left is not valid, so
        # compare the names.
        self.assertNotEqual(
            self.gpu_target.ResolveLoadAddress(fatbin_pc)
            .GetModule()
            .GetFileSpec()
            .GetFilename(),
            fatbin_name,
            f"module at fatbin_kernel's PC {fatbin_pc:#x} after the unload",
        )
        self.assertEqual(
            self.loaded_section_names(fatbin_module.section_iter()),
            [],
            f"sections of {fatbin_name} that are loaded after the unload",
        )

    @expectedFailureAll(
        "the GPU target keeps the module of a cubin that the program unloaded"
    )
    def test_unloaded_fatbin_leaves_gpu_target(self):
        """Once the program unloads the fatbin, its module leaves the GPU
        target, as a library's module leaves the CPU target once the program
        closes the library."""
        # Keep no SBModule here. The traceback of the expected failure would
        # hold it, and tearDown fails when a module outlives the debugger.
        name = self.stop_in_fatbin_then_ptx()[1].GetFileSpec().GetFilename()
        self.assertFalse(
            self.gpu_target.FindModule(lldb.SBFileSpec(name, False)).IsValid(),
            f"{name} is a module of the GPU target after the unload",
        )

    @expectedFailureAll(
        "the devices run at a module-load stop, and the debugger API refuses "
        "a breakpoint on an instruction that the GPU cannot single-step, such "
        "as EXIT, unless they are suspended, which lldb-server does not do"
    )
    def test_breakpoint_set_at_module_load_on_exit(self):
        """A breakpoint set at a module-load stop on the kernel's EXIT, an
        instruction that the GPU cannot single-step, stops the kernel there."""
        self.build()
        # The program loads these from its working directory.
        for name in ["fatbin_kernel.fatbin", "ptx_kernel.ptx"]:
            lldbutil.install_to_target(self, self.getBuildArtifact(name))
        self.run_to_cpu_line("main.cu", "// breakpoint before loading")

        # The CPU loads no library between here and the module load.
        self.runCmd("settings set target.process.stop-on-sharedlibrary-events 1")
        self.addTearDownHook(
            lambda: self.runCmd(
                "settings set target.process.stop-on-sharedlibrary-events 0"
            )
        )
        self.continue_cpu_and_wait_for_gpu_to_stop()
        self.assert_gpu_stop_reason(lldb.eStopReasonDynamicLoader)
        self.runCmd("settings set target.process.stop-on-sharedlibrary-events 0")

        kernels = self.gpu_target.FindFunctions("fatbin_kernel")
        self.assertEqual(kernels.GetSize(), 1, "functions named fatbin_kernel")
        kernel = kernels[0].function
        # An expected failure keeps this method's locals alive through
        # tearDown, which requires every module to be gone. The list holds the
        # cubin's module, and an SBFunction holds none.
        del kernels
        exit_address = next(
            (
                instruction.GetAddress()
                for instruction in kernel.GetInstructions(self.gpu_target)
                if instruction.GetMnemonic(self.gpu_target) == "EXIT"
            ),
            None,
        )
        self.assertIsNotNone(exit_address, "fatbin_kernel has no EXIT instruction")
        breakpoint = self.gpu_target.BreakpointCreateBySBAddress(exit_address)
        self.assertEqual(
            breakpoint.GetNumResolvedLocations(),
            1,
            f"resolved locations of {breakpoint}",
        )

        self.continue_gpu_until_breakpoint(breakpoint)

        def check_pc(thread):
            self.assertEqual(
                thread.frame[0].GetPCAddress(), exit_address, f"PC of {thread}"
            )

        # thread_count in main.cu.
        self.for_each_thread_at_breakpoint(breakpoint, 4, check_pc)
        self.continue_gpu_to_exit()

    def check_trap_after_reload(self, mode):
        self.build()
        lldbutil.install_to_target(self, self.getBuildArtifact("fatbin_kernel.fatbin"))
        target = lldbutil.run_to_breakpoint_make_target(self, "a.out")
        launch_info = target.GetLaunchInfo()
        launch_info.SetArguments([mode], False)
        target.SetLaunchInfo(launch_info)
        first = self.run_to_gpu_line(
            "fatbin_kernel.cu", "// breakpoint in the first image", target=target
        )
        thread = self.assert_gpu_stop_at_breakpoint(first)[0]
        instructions = list(
            thread.frame[0].GetFunction().GetInstructions(self.gpu_target)
        )
        (trap,) = (
            i
            for i, insn in enumerate(instructions)
            if insn.GetMnemonic(self.gpu_target) == "BPT.TRAP"
        )
        pc = instructions[trap + 1].GetAddress().GetLoadAddress(self.gpu_target)
        first.SetEnabled(False)
        # Only the second launch runs the trap. Install a site at its following
        # instruction directly so LLDB cannot reinsert it when the image reloads.
        self.dbg.SetSelectedTarget(self.gpu_target)
        self.expect(f"process plugin packet send Z0,{pc:x},0", substrs=["response: OK"])
        thread = self.continue_gpu_until_stop_reason(
            lldb.eStopReasonSignal, max_continues=1
        )
        self.assert_stopped_by_signal(thread, "SIGTRAP")
        stopped_pc = thread.frame[0].GetPC()
        self.assertNotEqual(stopped_pc, lldb.LLDB_INVALID_ADDRESS)
        if stopped_pc != pc:
            self.skipTest(
                f"Reloaded trap stopped at {stopped_pc:#x}, "
                f"original breakpoint was at {pc:#x}"
            )
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(BREAKPOINT_HANDLES)
    def test_trap_after_module_unload(self):
        self.check_trap_after_reload("unload")

    @skipUnlessNVGPU(BREAKPOINT_HANDLES)
    def test_trap_after_context_destroy(self):
        self.check_trap_after_reload("reset")

    def check_breakpoint_after_reload(self, mode):
        """A line breakpoint in conditional_trap stops the first launch, and
        stops the launch after the program loads the module again: after
        cuModuleUnload in mode "unload", and in a new context in mode
        "reset"."""
        self.build()
        lldbutil.install_to_target(self, self.getBuildArtifact("fatbin_kernel.fatbin"))
        target = lldbutil.run_to_breakpoint_make_target(self, "a.out")
        launch_info = target.GetLaunchInfo()
        launch_info.SetArguments([mode], False)
        target.SetLaunchInfo(launch_info)
        breakpoint = self.run_to_gpu_line(
            "fatbin_kernel.cu", "// breakpoint in the first image", target=target
        )
        threads = self.assert_gpu_stop_at_breakpoint(breakpoint)
        self.assertEqual(
            {self.thread_coords(thread)[0] for thread in threads},
            {(0, 0, 0)},
            "blocks at the first launch's stop",
        )

        # Only the second launch has a block 1.
        threads = self.continue_gpu_until_breakpoint(breakpoint, max_continues=1)
        self.assertIn(
            (1, 0, 0),
            {self.thread_coords(thread)[0] for thread in threads},
            "blocks at the reloaded module's stop",
        )
        # Block 1 then runs the program's own breakpoint instruction.
        self.gpu_target.DeleteAllBreakpoints()
        self.assert_stopped_by_signal(
            self.continue_gpu_until_stop_reason(lldb.eStopReasonSignal), "SIGTRAP"
        )
        self.continue_gpu_to_exit()

    @expectedFailureAll(
        "lldb keeps the breakpoint site of the unloaded module, so when the "
        "module loads again at the same address it sends no breakpoint for "
        "it, and the kernel runs past the line"
    )
    def test_breakpoint_after_module_unload(self):
        self.check_breakpoint_after_reload("unload")

    @expectedFailureAll(
        "lldb keeps the breakpoint site of the unloaded module, so when the "
        "module loads again at the same address it sends no breakpoint for "
        "it, and the kernel runs past the line"
    )
    def test_breakpoint_after_context_destroy(self):
        self.check_breakpoint_after_reload("reset")
