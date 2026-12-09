"""
Test the startDebugging reverse request with which lldb-dap asks its client
to start a session for the GPU of a CUDA program.
"""

import lldbdap_testcase
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test.tools.gpu import nvgpu_decorators


class TestDAP_gpu_start_debugging(lldbdap_testcase.DAPTestCaseBase):
    SOURCE = "start_debugging.cu"

    def setUp(self):
        super().setUp()
        reason = nvgpu_decorators.device_skip_reason()
        if reason:
            self.skipTest(reason)

    def test_start_debugging_request(self):
        """Test that lldb-dap sends one startDebugging request once the
        program has started CUDA, and what the request names."""
        self.build_and_launch(self.getBuildArtifact("a.out"))
        line = line_number(self.SOURCE, "// cpu breakpoint after CUDA starts")
        breakpoint_ids = self.set_source_breakpoints(self.SOURCE, [line])
        self.continue_to_breakpoints(breakpoint_ids)

        self.assertEqual(
            len(self.dap_server.reverse_requests),
            1,
            "expected one startDebugging reverse request",
        )
        request = self.dap_server.reverse_requests[0]
        self.assertEqual(request["command"], "startDebugging")
        arguments = request["arguments"]
        self.assertEqual(arguments["request"], "attach")
        configuration = arguments["configuration"]
        self.assertEqual(configuration["name"], "NVIDIA GPU Session")
        # The session attaches to a target that exists: the client passes
        # both IDs back in its attach request.
        self.assertIsInstance(configuration["debuggerId"], int)
        self.assertIsInstance(configuration["targetId"], int)
