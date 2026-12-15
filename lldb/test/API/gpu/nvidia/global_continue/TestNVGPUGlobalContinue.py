"""Continue through the same breakpoint on two warps or two devices."""

import lldb
from lldbsuite.test.tools.gpu.nvgpu_decorators import (
    DeviceCount,
    Driver,
    skipUnlessNVGPU,
)
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase

SOURCE = "global_continue.cu"


class TestNVGPUGlobalContinue(NVGPUTestCaseBase):
    def check_shared_breakpoint(self, devices: int) -> None:
        target = self.make_shared_target("global_continue", args=[str(devices)])
        # The host must release the warps while their kernels run.
        launch = target.GetLaunchInfo()
        launch.SetEnvironmentEntries(["CUDA_LAUNCH_BLOCKING=0"], True)
        target.SetLaunchInfo(launch)
        self.run_to_cpu_line(SOURCE, "// both warps running", target=target)
        self.setAsync(True)
        self.assertEqual(self.pull_state(self.gpu_process), lldb.eStateRunning)
        self.assertSuccess(self.gpu_process.Stop(), "interrupt both warps")
        self.wait_for_gpu_to_stop()
        self.assert_stopped_by_signal(self.gpu_process.GetSelectedThread(), "SIGSTOP")
        threads = self.gpu_process.threads
        self.assertEqual(len(threads), 2)
        self.assertEqual(
            len({self.thread_physical_coords(t)[0] for t in threads}), devices
        )

        breakpoint = self.gpu_breakpoint(SOURCE, "// shared breakpoint")
        self.assertSuccess(self.cpu_process.Continue(), "release the first warp")
        self.continue_gpu_until_breakpoint(breakpoint, max_continues=1)
        first = self.one_thread_at(breakpoint)
        self.assert_int_variable(first.frame[0], "index", 0)
        first_device = self.thread_physical_coords(first)[0]
        pc = first.frame[0].GetPC()

        self.continue_gpu_to_same_breakpoint(breakpoint)
        second = self.one_thread_at(breakpoint)
        self.assert_int_variable(second.frame[0], "index", 1)
        if devices == 2:
            # Each device can load the kernel at a different address.
            self.assertNotEqual(self.thread_physical_coords(second)[0], first_device)
        else:
            self.assertEqual(second.frame[0].GetPC(), pc)
        self.assertEqual(breakpoint.GetHitCount(), 2)
        self.continue_gpu_to_exit(keep_breakpoints=True)

    @skipUnlessNVGPU(Driver(at_least=(13, 2)))
    def test_continue_to_another_warp(self):
        self.check_shared_breakpoint(1)

    @skipUnlessNVGPU(DeviceCount(at_least=2), Driver(at_least=(13, 2)))
    def test_continue_to_another_device(self):
        self.check_shared_breakpoint(2)
