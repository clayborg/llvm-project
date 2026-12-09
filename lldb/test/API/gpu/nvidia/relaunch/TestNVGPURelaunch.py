from lldbsuite.test.decorators import expectedFailureAll
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase

SOURCE = "relaunch.cu"


class TestNVGPURelaunch(NVGPUTestCaseBase):
    """Tests for a kernel that the program launches more than once."""

    @expectedFailureAll(
        "the CUDA debugger API reports the grid of the first launch, its block "
        "dimensions included, for a graph kernel node relaunched with others"
    )
    def test_relaunch_with_other_block_dimensions(self):
        """The threads of a CUDA graph launched again with other block
        dimensions report the thread indices and block dimensions of the new
        launch, even when it has the grid ID of the earlier one."""
        self.build()
        breakpoint = self.run_to_gpu_line(SOURCE, "// breakpoint")
        first_grid = self.thread_grid(self.assert_gpu_stop_at_breakpoint(breakpoint)[0])
        self.assertEqual(
            self.for_each_thread_at_breakpoint(breakpoint, 64),
            {((0, 0, 0), (x, 0, 0)) for x in range(64)},
            "the threads of the first launch, one block of 64 x 1",
        )

        stopped = self.continue_gpu_until_breakpoint(breakpoint)
        launches = (
            f"grid {self.thread_grid(stopped[0])}, after the first launch's "
            f"grid {first_grid}"
        )
        self.assertEqual(
            {self.thread_coords(thread) for thread in self.gpu_process.threads},
            {((0, 0, 0), (x, y, 0)) for y in range(8) for x in range(8)},
            f"the threads of the second launch, one block of 8 x 8 ({launches})",
        )
        self.assertEqual(
            self.read_vec3_register(stopped[0].frame[0], "blockDim"),
            [8, 8, 1],
            f"blockDim of the second launch ({launches})",
        )

        self.continue_gpu_to_exit()
        self.assert_stdout_contains("both launches finished")
