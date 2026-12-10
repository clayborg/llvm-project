"""
Test lldb-dap with the GPU session of the mock GPU plug-in.
"""

import dap_server
import lldbdap_testcase
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestDAP_mock_gpu(lldbdap_testcase.DAPTestCaseBase):
    def test_both_sessions_end_when_program_exits(self):
        """Each of the two sessions that share a debugger sends exited and
        terminated events when the program exits, whichever of the two
        processes exits first."""
        self.build()
        _, connection = self.start_server(connection="listen://localhost:0")
        self.dap_server = dap_server.DebugAdapterServer(
            connection=connection, log_file=self.getBuildArtifact("dap.txt")
        )
        self.launch(self.getBuildArtifact("a.out"), disconnectAutomatically=False)
        line = line_number("main.c", "// break here")
        breakpoint_ids = self.set_source_breakpoints("main.c", [line])
        self.continue_to_breakpoints(breakpoint_ids)

        gpu_sessions = list(self.dap_server.get_child_sessions().values())
        self.assertEqual(len(gpu_sessions), 1, "expected one GPU session")
        gpu_session = gpu_sessions[0]

        # The GPU process exits when lldb-server does, which is when the
        # program exits, but only a running process notices.
        gpu_session.request_continue()
        self.dap_server.request_continue()
        self.dap_server.wait_for_exited()
        self.dap_server.wait_for_terminated()
        gpu_session.wait_for_exited()
        gpu_session.wait_for_terminated()

        gpu_session.request_disconnect()
        self.dap_server.request_disconnect()
