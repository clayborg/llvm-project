"""
Test the inlined blocks of a GPU core whose cubin has only a line table
(-lineinfo), which describes inlined calls with NVIDIA's encoding of the
context and function_name registers of DWARF issue 140906.1.
"""

import lldb
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_core_testcase import NVGPUCoreTestCaseBase


class TestNVGPUInlineFrames(NVGPUCoreTestCaseBase):
    SOURCE = "inline_frames.cu"

    # This variable holds each inlined function, innermost first, with the
    # marker of the line it is called from.
    INLINED = [
        ("leaf", "// call leaf"),
        ("inner", "// call inner"),
        ("middle", "// call middle"),
        ("outer", "// call outer"),
    ]

    def test_inlined_blocks_at_the_faulting_store(self):
        """Test that the faulting store's code is in a block for each level of
        inlining, each with the line of its call site, inside kern.

        The addresses come from the store's line, not from the fault: some
        GPUs report the fault at a later instruction, such as the kernel's
        EXIT, so the faulting thread's PC can be outside every inlined call.
        """
        self.build()
        target, _ = self.generate_and_load_core()
        store_line = line_number(self.SOURCE, "// faulting store")
        addresses = [
            entry.GetStartAddress()
            for module in target.module_iter()
            for compile_unit in module.compile_unit_iter()
            for entry in compile_unit
            if entry.GetLine() == store_line
            and entry.GetFileSpec().GetFilename() == self.SOURCE
        ]
        self.assertTrue(addresses, f"no line table entry for line {store_line}")

        expected = [
            (name, line_number(self.SOURCE, marker)) for name, marker in self.INLINED
        ]
        for address in addresses:
            context = target.ResolveSymbolContextForAddress(
                address, lldb.eSymbolContextEverything
            )
            chain = []
            block = context.GetBlock()
            while block.IsValid():
                if block.IsInlined():
                    chain.append(
                        (
                            block.GetInlinedName().split("(")[0],
                            block.GetInlinedCallSiteLine(),
                        )
                    )
                block = block.GetParent()
            self.assertEqual(chain, expected, f"inlined blocks at {address}")
            self.assertEqual(
                context.GetFunction().GetName().split("(")[0],
                "kern",
                f"function at {address}",
            )
