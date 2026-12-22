"""Test independent GPU execution from the first loader stop through exit."""

from amdgpu_testcase import AmdGpuTestCaseBase


class GpuCpuSyncTestCase(AmdGpuTestCaseBase):
    def test_gpu_breakpoint_without_cpu_breakpoint(self):
        """Set a GPU breakpoint before the first dispatch without a CPU breakpoint."""
        self.build()
        threads = self.run_to_gpu_breakpoint("gpu_cpu_sync.hip", "// GPU BREAKPOINT")
        self.assertTrue(threads, "a GPU lane should hit the breakpoint")

        # Leave the CPU running. When the host unloads the code object at
        # exit, the wave from the breakpoint stop no longer exists.
        self.continue_gpu_to_exit()
