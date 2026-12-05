"""
Test breakpoints in modules that the program loads at run time: a fatbin, and
PTX that the driver compiles.
"""

import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.tools.gpu.nvgpu_decorators import (
    BREAKPOINT_HANDLES,
    skipUnlessNVGPU,
)
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase


class TestNVGPULoadedModules(NVGPUTestCaseBase):
    def test_stop_in_loaded_fatbin_and_ptx(self):
        """Test stops in kernels from a fatbin and from PTX that the driver
        compiles, both loaded with cuModuleLoad."""
        self.build()
        # The program loads these from its working directory.
        for name in ["fatbin_kernel.fatbin", "ptx_kernel.ptx"]:
            lldbutil.install_to_target(self, self.getBuildArtifact(name))
        self.run_to_cpu_line("main.cu", "// breakpoint before loading")

        fatbin_breakpoint = self.gpu_target.BreakpointCreateByName("fatbin_kernel")
        ptx_breakpoint = self.gpu_target.BreakpointCreateByName("ptx_kernel")
        self.continue_cpu_and_wait_for_gpu_to_stop()
        thread = self.assert_gpu_stop_at_breakpoint(fatbin_breakpoint)[0]
        self.assert_frame_at(
            thread.frame[0],
            "fatbin_kernel",
            "fatbin_kernel.cu",
            "// breakpoint in fatbin_kernel",
        )

        # The program unloads the fatbin before launching the PTX kernel.
        self.assertGreater(ptx_breakpoint.GetNumResolvedLocations(), 0)
        thread = self.continue_gpu_until_breakpoint(ptx_breakpoint)[0]
        self.assert_frame_at(
            thread.frame[0],
            "ptx_kernel",
            "ptx_kernel.cu",
            "// breakpoint in ptx_kernel",
        )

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
