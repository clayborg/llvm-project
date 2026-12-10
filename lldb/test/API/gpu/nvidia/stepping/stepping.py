"""What the GPU stepping tests share: running step.cu's kernels to a marked
line."""

from typing import Tuple

import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.lldbtest import line_number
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

    def break_before_host_exit(self) -> lldb.SBBreakpoint:
        """Keep the host alive when the stepped kernel's last warp exits."""
        breakpoint = self.cpu_target.BreakpointCreateByLocation(
            SOURCE, line_number(SOURCE, "// before host exit")
        )
        self.assertEqual(breakpoint.GetNumLocations(), 1)
        return breakpoint

    def continue_past_kernel_exit(self, breakpoint: lldb.SBBreakpoint) -> None:
        """Resume the GPU, release the host from its breakpoint and verify exit."""
        self.setAsync(True)
        self.assertSuccess(self.gpu_process.Continue(), "continue GPU process")
        self.wait_for_stop(self.cpu_process)
        threads = lldbutil.get_threads_stopped_at_breakpoint(
            self.cpu_process, breakpoint
        )
        self.assertEqual(len(threads), 1, "CPU thread at the host exit breakpoint")
        self.cpu_target.BreakpointDelete(breakpoint.GetID())
        self.assertSuccess(self.cpu_process.Continue(), "continue CPU process")
        self.assert_exit_status(0)
