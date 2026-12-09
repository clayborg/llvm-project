import re

import lldb
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase

SOURCE = "concurrent_kernels.cu"
KERNELS = ("firstKernel", "secondKernel")
# A kernel's name followed by its parameters, wherever it is in a frame's
# function name, which can put a namespace or a return type before it.
KERNEL_NAME = re.compile(r"\b(%s)\(" % "|".join(KERNELS))
# The threads of both kernels, each of which runs 2 blocks of 32 threads.
THREADS = 2 * 2 * 32
# The (x, y) shape of each kernel's blocks. They differ, so that a thread given
# the other grid's block dimensions reports thread indices its kernel lacks.
BLOCK_SHAPES = {"firstKernel": (32, 1), "secondKernel": (16, 2)}


class TestNVGPUConcurrentKernels(NVGPUTestCaseBase):
    """Tests for two kernels that are resident on the GPU at the same time."""

    def kernel_of(self, thread: lldb.SBThread) -> str:
        """Return which of the two kernels `thread` runs, from its call stack."""
        names = [frame.GetFunctionName() or "" for frame in thread.frames]
        for name in names:
            match = KERNEL_NAME.search(name)
            if match:
                return match.group(1)
        self.fail(f"{thread.GetName()} runs neither kernel; its frames: {names}")

    def test_threads_report_the_grid_of_their_launch(self):
        """With two kernels resident, every GPU thread reports the (context,
        grid ID) of its launch: each grid holds the threads of one kernel, both
        grids are in the program's one context, and the threads of the two
        grids that have the same block and thread indices differ in their
        grid. Each kernel's threads report the block dimensions and thread
        indices of their own launch, whose blocks have another shape."""
        self.build()
        breakpoint = self.run_to_gpu_line(SOURCE, "// breakpoint")
        stopped = self.assert_gpu_stop_at_breakpoint(breakpoint)
        if not self.read_int_variable(stopped[0].frame[0], "other_started"):
            self.skipTest("the GPU did not run the two kernels at the same time")

        kernels_by_grid = {}
        threads_by_kernel = {}
        for thread in self.gpu_process.threads:
            kernel = self.kernel_of(thread)
            kernels_by_grid.setdefault(self.thread_grid(thread), set()).add(kernel)
            threads_by_kernel.setdefault(kernel, []).append(thread)
        for kernel, (width, height) in BLOCK_SHAPES.items():
            threads = threads_by_kernel.get(kernel, [])
            self.assertEqual(
                {self.thread_coords(thread) for thread in threads},
                {
                    ((block, 0, 0), (x, y, 0))
                    for block in range(2)
                    for y in range(height)
                    for x in range(width)
                },
                f"the block and thread indices of the threads of {kernel}",
            )
            self.assertEqual(
                self.read_vec3_register(threads[0].frame[0], "blockDim"),
                [width, height, 1],
                f"blockDim in {kernel}",
            )
        self.assertCountEqual(
            [sorted(kernels) for kernels in kernels_by_grid.values()],
            [[kernel] for kernel in KERNELS],
            f"the kernels that the threads of each grid run: {kernels_by_grid}",
        )
        self.assertEqual(
            len({context for context, _ in kernels_by_grid}),
            1,
            f"the contexts of the grids {list(kernels_by_grid)}",
        )

        # The first thread of each kernel recorded that its kernel runs, so
        # it is resident whichever kernel stopped first.
        first_threads = [
            thread
            for thread in self.gpu_process.threads
            if self.thread_coords(thread) == ((0, 0, 0), (0, 0, 0))
        ]
        self.assertCountEqual(
            [self.thread_grid(thread) for thread in first_threads],
            list(kernels_by_grid),
            "the grids of the threads with block and thread index (0, 0, 0)",
        )

        self.continue_gpu_to_exit()
        self.assert_stdout_contains(
            f"{THREADS} of {THREADS} threads ran while the other kernel ran"
        )
