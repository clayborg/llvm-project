"""What the GPU stepping tests share: running step.cu's kernels to a marked
line."""

from typing import Tuple

import lldb
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase

SOURCE = "step.cu"
EXE = "step"


class SteppingTestCase(NVGPUTestCaseBase):
    """A test of step.cu. The test files in this directory derive from this."""

    def run_to_kernel_breakpoint(
        self, kernel: str, marker: str, *, keep_breakpoint: bool = False
    ) -> Tuple[lldb.SBBreakpoint, lldb.SBThread]:
        """Run the kernel that the program's argument `kernel` names to the
        line marked `marker`, and return the breakpoint and a thread that
        stopped there. Unless `keep_breakpoint` is True, the breakpoint is
        disabled so that the steps that follow stop for nothing else."""
        target = self.make_shared_target(EXE, args=[kernel])
        self.run_to_cpu_line(SOURCE, "// before kernel launch", target=target)
        breakpoint = self.gpu_breakpoint(SOURCE, marker)
        self.continue_cpu_and_wait_for_gpu_to_stop()
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]
        if not keep_breakpoint:
            breakpoint.SetEnabled(False)
        return breakpoint, thread

    def run_to_kernel_line(self, kernel: str, marker: str) -> lldb.SBThread:
        """Run the kernel named `kernel` to `marker` with the breakpoint
        disabled, and return a thread that stopped there."""
        _, thread = self.run_to_kernel_breakpoint(kernel, marker)
        return thread
