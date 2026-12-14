"""
Test the inlined frames of a GPU core whose cubin has only a line table
(-lineinfo), which describes inlined calls with NVIDIA's encoding of the
context and function_name registers of DWARF issue 140906.1.
"""

import lldb
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_core_testcase import NVGPUCoreTestCaseBase


class TestNVGPUInlineFrames(NVGPUCoreTestCaseBase):
    SOURCE = "inline_frames.cu"

    def test_every_inlined_frame(self):
        """Test that the faulting thread's backtrace has a frame for each level
        of inlining, with the line of each call site, and the kernel last."""
        self.build()
        _, process = self.generate_and_load_core()
        thread = process.GetSelectedThread()
        self.assertTrue(thread.IsValid(), "no selected thread in the core")

        expected = [
            ("leaf", "// faulting store", True),
            ("inner", "// call leaf", True),
            ("middle", "// call inner", True),
            ("outer", "// call middle", True),
            ("kern", "// call outer", False),
        ]
        frames = [thread.GetFrameAtIndex(i) for i in range(thread.GetNumFrames())]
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
