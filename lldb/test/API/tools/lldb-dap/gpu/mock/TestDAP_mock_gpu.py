"""
Test lldb-dap with the GPU session of the mock GPU plug-in.
"""

import dap_server
import lldbdap_testcase
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestDAP_mock_gpu(lldbdap_testcase.DAPTestCaseBase):
    def run_to_gpu_session(self):
        """Launch the program from an lldb-dap server and run it to the
        breakpoint, by which the client has started the GPU session. Return
        that session."""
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
        return gpu_sessions[0]

    def test_both_sessions_end_when_program_exits(self):
        """Each of the two sessions that share a debugger ends when the
        program exits, whichever of the two processes ends first: the CPU
        session sends exited and terminated events, the GPU session a
        terminated event."""
        gpu_session = self.run_to_gpu_session()

        # The GPU process ends with lldb-server, which is when the program
        # exits. Resume it so that it notices.
        gpu_session.request_continue()
        self.dap_server.request_continue()
        self.dap_server.wait_for_exited()
        self.dap_server.wait_for_terminated()
        # Whether lldb reports an exit of the GPU process or detaches from
        # it, which has no exit code, is not lldb-dap's business. Either way
        # the session is told that it is over.
        gpu_session.wait_for_terminated()

        gpu_session.request_disconnect()
        self.dap_server.request_disconnect()

    def test_gpu_session_ends_when_cpu_session_kills_the_program(self):
        """Ending the CPU session with the program detaches lldb from the GPU
        process, which leaves the GPU session nothing to debug, so it sends a
        terminated event."""
        gpu_session = self.run_to_gpu_session()

        self.dap_server.request_disconnect(terminateDebuggee=True)
        gpu_session.wait_for_terminated()

        gpu_session.request_disconnect()

    def test_gpu_session_ends_when_cpu_session_detaches(self):
        """Detaching the CPU session from the program detaches lldb from the
        GPU process too, so the GPU session sends a terminated event."""
        gpu_session = self.run_to_gpu_session()

        self.dap_server.request_disconnect(terminateDebuggee=False)
        gpu_session.wait_for_terminated()

        gpu_session.request_disconnect()
