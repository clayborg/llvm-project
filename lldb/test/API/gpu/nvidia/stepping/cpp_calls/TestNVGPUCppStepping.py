from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_decorators import WARP_STEPPING, skipUnlessNVGPU
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase

SOURCE = "calls.cu"


class TestNVGPUCppStepping(NVGPUTestCaseBase):
    def check_step_into(
        self, call: str, caller: str, callee: str, definition: str
    ) -> None:
        breakpoint = self.run_to_gpu_line(
            SOURCE, call, target=self.make_shared_target("calls")
        )
        thread = self.assert_gpu_stop_at_breakpoint(breakpoint)[0]
        self.assert_frame_at(thread.frame[0], caller, SOURCE, call)
        breakpoint.SetEnabled(False)

        self.step_into_gpu_thread(thread, line_number(SOURCE, definition))
        self.assert_frame_at(thread.frame[0], callee, SOURCE, definition)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_step_into_constructor(self):
        """A source step at the object's declaration enters its constructor."""
        self.check_step_into(
            "// constructor call", "Run()", "Add::Add(int)", "Add(int n)"
        )

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_step_into_virtual_override(self):
        """A source step through a base pointer enters the derived override."""
        self.check_step_into(
            "// virtual call", "Dispatch(Operation*)", "Add::apply(int)", "override"
        )
