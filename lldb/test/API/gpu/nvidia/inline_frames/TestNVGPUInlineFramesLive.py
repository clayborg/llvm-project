"""
Test the inlined frames of a GPU thread stopped in a kernel whose cubin has
only a line table (-lineinfo), which describes inlined calls with NVIDIA's
encoding of the context and function_name registers of DWARF issue 140906.1.
"""

import lldb
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase


class TestNVGPUInlineFramesLive(NVGPUTestCaseBase):
    SOURCE = "inline_frames.cu"

    def test_every_inlined_frame_at_a_breakpoint(self):
        """Test that a thread stopped at the store has a frame for each level
        of inlining, with the line of each call site, and the kernel last.

        The thread stops before the store runs, so the test doesn't depend on
        where the GPU reports the fault."""
        self.build()
        breakpoint = self.run_to_gpu_line(self.SOURCE, "// faulting store")
        threads = [
            thread
            for thread in self.gpu_process.threads
            if thread.GetStopReason() == lldb.eStopReasonBreakpoint
            and thread.GetStopReasonDataAtIndex(0) == breakpoint.GetID()
        ]
        self.assertTrue(threads, f"no GPU thread stopped at {breakpoint}")
        thread = threads[0]

        expected = [
            ("leaf", "// faulting store", True),
            ("inner", "// call leaf", True),
            ("middle", "// call inner", True),
            ("outer", "// call middle", True),
            ("kern", "// call outer", False),
        ]
        frames = list(thread.frames)
        self.assertEqual(
            [frame.GetFunctionName().split("(")[0] for frame in frames],
            [name for name, _, _ in expected],
        )
        for frame, (name, marker, inlined) in zip(frames, expected):
            self.assertEqual(
                frame.GetLineEntry().GetLine(),
                line_number(self.SOURCE, marker),
                f"line of frame {frame.GetFrameID()} ({name})",
            )
            self.assertEqual(frame.IsInlined(), inlined, f"frame {name} inlined")
            self.assertEqual(
                frame.GetLineEntry().GetFileSpec().GetFilename(), self.SOURCE
            )

        # Continuing would run the faulting store, so end here.
        self.assertSuccess(self.cpu_process.Kill(), "kill the CPU process")
