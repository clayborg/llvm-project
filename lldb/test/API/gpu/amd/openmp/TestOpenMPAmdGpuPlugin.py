"""
Test debugging an OpenMP target region offloaded to an AMD GPU.
"""

import os

import lldb
from amdgpu_testcase import *
from lldbsuite.test import configuration
from lldbsuite.test.lldbtest import *


class OpenMPAmdGpuTestCase(AmdGpuTestCaseBase):
    def setUp(self):
        super().setUp()
        hipcc = configuration.hipcc_path
        clang = os.path.join(os.path.dirname(hipcc), "..", "llvm", "bin", "clang")
        if not os.path.exists(clang):
            self.skipTest("needs the ROCm clang next to hipcc for OpenMP offload")

    def test_target_region_breakpoint(self):
        """The offload image is a slice of the program file that no container
        plug-in lists. The GPU target should still load it, so a breakpoint
        in the target region resolves and stops on the GPU."""
        self.build()
        # Fail instead of running the target region on the CPU.
        self.runCmd("settings set target.env-vars OMP_TARGET_OFFLOAD=MANDATORY")

        threads = self.run_to_gpu_breakpoint("omp.c", "// GPU BREAKPOINT")
        self.assertNotEqual(len(threads), 0, "should stop in the target region")

        exe = self.getBuildArtifact("a.out")
        gpu_modules = [
            module
            for module in self.gpu_target.module_iter()
            if module.GetFileSpec().fullpath == exe
        ]
        self.assertEqual(
            len(gpu_modules), 1, "the GPU target should load the offload image"
        )

        frame = threads[0].GetFrameAtIndex(0)
        self.assertEqual(
            frame.GetLineEntry().GetLine(), line_number("omp.c", "// GPU BREAKPOINT")
        )
        firstpriv_val = frame.FindVariable("firstpriv_val")
        self.assertTrue(firstpriv_val.IsValid(), "firstpriv_val should be visible")
        self.assertEqual(firstpriv_val.GetValueAsSigned(), 42)
