"""
Basic tests for the Mock GPU Plugin.
"""

import json
import os
import re

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from lldbsuite.test.tools.gpu.gpu_testcase import GpuTestCaseBase

CPU_BEFORE_BREAKPOINT_COMMENT = "// CPU BREAKPOINT - BEFORE INITIALIZE"
CPU_AFTER_BREAKPOINT_COMMENT = "// CPU BREAKPOINT - AFTER INITIALIZE"
GPU_BREAKPOINT_COMMENT = "// MOCK GPU BREAKPOINT"
SOURCE_FILE = "hello_world.cpp"


def get_sent_symbols(log_file):
    """Return the name and value of each symbol that lldb sent in a
    jGPUPluginSymbols packet, in the order sent, from a gdb-remote packet log."""
    sent = []
    with open(log_file) as log:
        for line in log:
            _, found, packet = line.partition("send packet: $jGPUPluginSymbols:")
            if not found:
                continue
            # Drop the checksum, then undo the escaping of special characters
            # as '}' followed by the character XOR 0x20.
            payload = re.sub(
                r"\}(.)",
                lambda match: chr(ord(match.group(1)) ^ 0x20),
                packet.rpartition("#")[0],
            )
            args = json.loads(payload)
            sent.extend((s["name"], s.get("value")) for s in args["symbol_values"])
    return sent


class BasicMockGpuTestCase(GpuTestCaseBase):
    def common_setup(self, multi_thread=False):
        """Build the test program and run to the CPU breakpoint."""
        super().setUp()
        if multi_thread:
            self.set_plugin_env("LLDB_MOCK_GPU_MULTI_THREAD", "1")
        self.build()
        self.source_spec = lldb.SBFileSpec(SOURCE_FILE, False)
        (cpu_target, cpu_process, cpu_thread, cpu_bkpt) = lldbutil.run_to_source_breakpoint(
            self, CPU_BEFORE_BREAKPOINT_COMMENT, self.source_spec
        )

    def test_mock_gpu_two_targets(self):
        """
        Verify that two targets exist: one CPU and one mock GPU.
        Ensures the GPU thread is correctly named.
        """
        self.common_setup()
        # Check that there is one CPU target before GPU is initialized.
        self.assertEqual(self.dbg.GetNumTargets(), 1, "There is one CPU target")

        # Continue to the breakpoint after GPU is initialized.
        lldbutil.continue_to_source_breakpoint(self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec)

        # Check that there are two targets.
        self.assertEqual(self.dbg.GetNumTargets(), 2, "There are two targets")

        # Check the CPU target.
        self.assertIsNotNone(self.cpu_target, "CPU target should exist")
        self.assertTrue(self.cpu_target.GetProcess().IsValid(), "CPU process is valid")

        # Check the GPU target.
        self.assertIsNotNone(self.gpu_target, "GPU target should exist")
        self.assertTrue(self.gpu_process.IsValid(), "GPU process is valid")
        gpu_thread = self.gpu_process.GetThreadAtIndex(0)
        self.assertEqual(
            gpu_thread.GetName(),
            "Mock GPU Thread Name",
            "GPU thread has the right name",
        )

    def set_plugin_env(self, name, value):
        """Set an environment variable the Mock GPU plug-in reads, restoring
        it after the test. lldb-server inherits it from this process."""
        previous = os.environ.get(name)
        os.environ[name] = value

        def restore():
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous

        self.addTearDownHook(restore)

    def test_mock_gpu_target_group(self):
        """
        Verify that the CPU and GPU targets are in one target group once the
        GPU connects, and that deleting both targets removes the group.
        """
        self.common_setup()
        self.expect("target groups list", substrs=["No target groups."])

        # Continue to the breakpoint after GPU is initialized.
        lldbutil.continue_to_source_breakpoint(self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec)
        self.expect(
            "target groups list",
            substrs=[
                "group #0: CPU and accelerator targets",
                "target #0: CPU",
                "target #1: accelerator",
            ],
        )

        # Deleting a target takes it out of the group, and deleting the last
        # target removes the group.
        cpu_target = self.cpu_target
        self.assertTrue(self.dbg.DeleteTarget(self.gpu_target))
        self.expect(
            "target groups list",
            substrs=["group #0: CPU and accelerator targets", "target #0: CPU"],
        )
        self.expect("target groups list", substrs=["target #1"], matching=False)
        self.assertTrue(self.dbg.DeleteTarget(cpu_target))
        self.expect("target groups list", substrs=["No target groups."])

    def test_mock_gpu_connection_failure_removes_target_group(self):
        """
        Verify that when lldb can't connect to the GPU, the target group it
        formed for the CPU and GPU targets is removed again.
        """
        self.set_plugin_env("LLDB_MOCK_GPU_CONNECT_URL", "connect://localhost:0")
        # Don't use common_setup(): it calls setUp() again, which drops the
        # tearDown hook that restores the environment.
        self.build()
        source_spec = lldb.SBFileSpec(SOURCE_FILE, False)
        lldbutil.run_to_source_breakpoint(self, CPU_BEFORE_BREAKPOINT_COMMENT, source_spec)

        # The connection fails at gpu_initialize, and the CPU process keeps
        # running.
        lldbutil.continue_to_source_breakpoint(self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, source_spec)
        self.expect("target groups list", substrs=["No target groups."])

    def test_mock_gpu_register_read(self):
        """
        Test that we can read registers from the mock GPU target
        and the "fake" register values are correct.
        """
        self.common_setup()
        # Continue to the breakpoint after GPU is initialized.
        lldbutil.continue_to_source_breakpoint(self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec)

        # Switch to the GPU target and read the registers.
        self.select_gpu()
        gpu_thread = self.gpu_process.GetThreadAtIndex(0)
        gpu_frame = gpu_thread.GetFrameAtIndex(0)
        gpu_registers_raw = lldbutil.get_registers(gpu_frame, "general purpose")

        # Convert the registers to a dictionary for easier checking.
        gpu_registers = {reg.GetName(): reg.GetValueAsUnsigned() for reg in gpu_registers_raw}

        expected_registers = {
            "R0": 0x0,
            "R1": 0x1,
            "R2": 0x2,
            "R3": 0x3,
            "R4": 0x4,
            "R5": 0x5,
            "R6": 0x6,
            "R7": 0x7,
            "SP": 0x8,
            "FP": 0x9,
            "PC": 0xA,
            "Flags": 0xB,
        }
        for reg_name, expected_value in expected_registers.items():
            self.assertIn(reg_name, gpu_registers)
            self.assertEqual(
                gpu_registers[reg_name],
                expected_value,
                f"Register {reg_name} value mismatch",
            )

    def test_mock_gpu_thread_extended_info(self):
        """
        Test that the jThreadExtendedInfo packet returns the JSON supplied by
        ThreadMockGPU::GetExtendedInfo().
        """
        self.common_setup()
        # Continue to the breakpoint after GPU is initialized.
        lldbutil.continue_to_source_breakpoint(self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec)

        self.select_gpu()
        gpu_thread = self.gpu_process.GetThreadAtIndex(0)

        expected_items = {
            "name": "Mock GPU Thread Name",
            # ProcessMockGPU::UpdateThreads() makes its thread inactive.
            "is_active": "false",
            "dispatch.kernel_name": "mock_gpu_kernel",
        }
        for path, expected_value in expected_items.items():
            stream = lldb.SBStream()
            self.assertTrue(
                gpu_thread.GetInfoItemByPathAsString(path, stream),
                f'extended thread info has a "{path}" item',
            )
            self.assertEqual(stream.GetData(), expected_value)

    def test_mock_gpu_breakpoint_hit(self):
        """Test that we can hit a breakpoint in the mock GPU kernel."""
        self.common_setup()
        # The mock GPU process can't set breakpoints, and its kernel is CPU
        # code, so the breakpoint goes in the CPU target. Reaching it means
        # continuing past the plug-in's breakpoints in gpu_initialize,
        # gpu_shlib_load and gpu_third_stop.
        gpu_bkpt = self.cpu_target.BreakpointCreateBySourceRegex(
            GPU_BREAKPOINT_COMMENT, self.source_spec
        )
        threads = lldbutil.continue_to_breakpoint(self.cpu_process, gpu_bkpt)
        self.assertTrue(threads, "The CPU process stopped at the breakpoint")

        # Check the breakpoint was hit.
        self.assertEqual(
            gpu_bkpt.GetHitCount(),
            1,
            "Breakpoint should have been hit once",
        )

    def test_copy_cpu_breakpoints_during_attaching(self):
        """Test that we can copy CPU breakpoints during attaching."""
        self.build()
        exe = self.getBuildArtifact("a.out")
        self.runCmd(f"file {exe}")
        gpu_breakpoint_comment_line = line_number(SOURCE_FILE, GPU_BREAKPOINT_COMMENT)

        self.runCmd(f"b {gpu_breakpoint_comment_line}")
        self.runCmd("r")

        self.assertTrue(self.gpu_process.IsValid())

    def test_mock_gpu_target_switch(self):
        """Test that we can switch targets between CPU and GPU."""

        self.common_setup()
        # Continue to the breakpoint after GPU is initialized.
        lldbutil.continue_to_source_breakpoint(self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec)

        self.select_gpu()

        self.runCmd("target switch")
        self.assertTrue(self.dbg.GetSelectedTarget() == self.cpu_target)

        self.runCmd("target switch")
        self.assertTrue(self.dbg.GetSelectedTarget() == self.gpu_target)

        self.runCmd("target switch")
        self.assertTrue(self.dbg.GetSelectedTarget() == self.cpu_target)

        self.runCmd("target switch mock-gpu")
        self.assertTrue(self.dbg.GetSelectedTarget() == self.gpu_target)

        self.runCmd("target switch mock-gpu")
        self.assertTrue(self.dbg.GetSelectedTarget() == self.gpu_target)

        self.runCmd("target switch cpu")
        self.assertTrue(self.dbg.GetSelectedTarget() == self.cpu_target)

        self.runCmd("target switch cpu")
        self.assertTrue(self.dbg.GetSelectedTarget() == self.cpu_target)

    def test_mock_gpu_program_exit_detaches_gpu(self):
        """Test that lldb detaches from the GPU process when the CPU process
        exits."""
        self.common_setup()
        lldbutil.continue_to_source_breakpoint(
            self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )

        gpu_process = self.gpu_process
        cpu_process = self.cpu_process
        self.assertSuccess(cpu_process.Continue())
        self.assertState(cpu_process.GetState(), lldb.eStateExited)
        self.wait_for_state(gpu_process, lldb.eStateDetached)

    def num_gpu_plugin_breakpoints(self):
        """Return the number of breakpoints the GPU plug-in set in the CPU
        target."""
        self.select_cpu()
        result = lldb.SBCommandReturnObject()
        self.dbg.GetCommandInterpreter().HandleCommand(
            "breakpoint list --internal", result
        )
        return result.GetOutput().count("Kind: GPU plug-in breakpoint")

    def test_mock_gpu_auto_gpu_breakpoints_off(self):
        """
        Test that with plugin.process.gdb-remote.auto-gpu-breakpoints off, a new
        GPU target gets no copy of the CPU breakpoints, and a GPU target that a
        later run reuses doesn't keep its breakpoints.
        """
        self.build()
        self.runCmd("settings set plugin.process.gdb-remote.auto-gpu-breakpoints false")
        source_spec = lldb.SBFileSpec(SOURCE_FILE, False)
        _, process, _, _ = lldbutil.run_to_source_breakpoint(
            self, CPU_BEFORE_BREAKPOINT_COMMENT, source_spec
        )
        lldbutil.continue_to_source_breakpoint(
            self, process, CPU_AFTER_BREAKPOINT_COMMENT, source_spec
        )
        self.assertGreater(self.cpu_target.GetNumBreakpoints(), 0)
        gpu_target = self.gpu_target
        self.assertEqual(gpu_target.GetNumBreakpoints(), 0)

        gpu_target.BreakpointCreateByName("gpu_kernel")
        self.assertSuccess(process.Kill())
        process = self.cpu_target.LaunchSimple(
            None, None, self.get_process_working_directory()
        )
        self.assertState(process.GetState(), lldb.eStateStopped)
        lldbutil.continue_to_source_breakpoint(
            self, process, CPU_AFTER_BREAKPOINT_COMMENT, source_spec
        )
        self.assertTrue(self.gpu_target == gpu_target)
        self.assertEqual(gpu_target.GetNumBreakpoints(), 0)

    def test_mock_gpu_rerun_reuses_gpu_target(self):
        """
        Test that running the program again connects the new GPU process to
        the GPU target of the first run. The target keeps the breakpoints set
        on it, and doesn't get a second copy of the CPU breakpoints.
        """
        self.common_setup()
        lldbutil.continue_to_source_breakpoint(
            self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )

        gpu_target = self.gpu_target
        gpu_target.BreakpointCreateByName("gpu_kernel")
        num_gpu_bkpts = gpu_target.GetNumBreakpoints()
        first_gpu_process_id = self.gpu_process.GetUniqueID()
        num_plugin_bkpts = self.num_gpu_plugin_breakpoints()

        self.assertSuccess(self.cpu_process.Kill())
        process = self.cpu_target.LaunchSimple(
            None, None, self.get_process_working_directory()
        )
        self.assertState(process.GetState(), lldb.eStateStopped)
        lldbutil.continue_to_source_breakpoint(
            self, process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )

        self.assertEqual(self.dbg.GetNumTargets(), 2)
        self.assertTrue(self.gpu_target == gpu_target)
        self.assertEqual(gpu_target.GetNumBreakpoints(), num_gpu_bkpts)
        self.assertNotEqual(self.gpu_process.GetUniqueID(), first_gpu_process_id)
        # The GPU plug-in's breakpoints in the CPU target are replaced, not
        # added to.
        self.assertEqual(self.num_gpu_plugin_breakpoints(), num_plugin_bkpts)

    def test_mock_gpu_rerun_copies_new_cpu_breakpoints(self):
        """A CPU breakpoint set before the second run is copied into the GPU
        target of that run, as one set before the first run is."""
        self.common_setup()
        lldbutil.continue_to_source_breakpoint(
            self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )
        cpu_target = self.cpu_target
        self.assertSuccess(self.cpu_process.Kill())
        cpu_target.BreakpointCreateByName("gpu_kernel")
        process = cpu_target.LaunchSimple(
            None, None, self.get_process_working_directory()
        )
        lldbutil.continue_to_source_breakpoint(
            self, process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )
        # The GPU target of the second run is the newest target.
        gpu_target = self.dbg.GetTargetAtIndex(self.dbg.GetNumTargets() - 1)
        breakpoints = [str(b) for b in gpu_target.breakpoint_iter()]
        self.assertTrue(
            any("name = 'gpu_kernel'" in b for b in breakpoints), breakpoints
        )

    def num_gpu_breakpoints_named(self, gpu_target, name):
        """Return the number of breakpoints of gpu_target that have name."""
        bkpts = lldb.SBBreakpointList(gpu_target)
        gpu_target.FindBreakpointsByName(name, bkpts)
        return bkpts.GetSize()

    def test_mock_gpu_rerun_drops_copies_of_deleted_cpu_breakpoints(self):
        """
        Test that a CPU breakpoint deleted before the second run doesn't reach
        the GPU in that run, as one deleted before the first run doesn't.
        """
        self.common_setup()
        cpu_target = self.cpu_target
        cpu_bkpt = cpu_target.BreakpointCreateByName("gpu_kernel")
        self.assertSuccess(cpu_bkpt.AddNameWithErrorHandling("deleted_cpu_bkpt"))
        lldbutil.continue_to_source_breakpoint(
            self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )
        gpu_target = self.gpu_target
        self.assertEqual(self.num_gpu_breakpoints_named(gpu_target, "deleted_cpu_bkpt"), 1)

        self.assertSuccess(self.cpu_process.Kill())
        self.assertTrue(cpu_target.BreakpointDelete(cpu_bkpt.GetID()))
        process = cpu_target.LaunchSimple(
            None, None, self.get_process_working_directory()
        )
        lldbutil.continue_to_source_breakpoint(
            self, process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )
        self.assertTrue(self.gpu_target == gpu_target)
        self.assertEqual(self.num_gpu_breakpoints_named(gpu_target, "deleted_cpu_bkpt"), 0)

    def test_mock_gpu_target_delete_keeps_cpu_process(self):
        """
        Test that deleting the GPU target leaves the CPU target running and no
        longer paired with it.
        """
        self.common_setup()
        lldbutil.continue_to_source_breakpoint(
            self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )

        # Another reference, such as lldb-dap's, can keep a deleted target
        # alive, so the CPU target has to forget it.
        held = lldb.SBTarget(self.gpu_target)
        self.assertTrue(self.dbg.DeleteTarget(self.gpu_target))
        self.assertFalse(held.IsValid())
        self.assertEqual(self.dbg.GetNumTargets(), 1)
        self.select_cpu()
        self.expect("target switch", error=True, substrs=["No GPU targets found."])

        cpu_process = self.cpu_process
        self.assertSuccess(cpu_process.Continue())
        self.assertState(cpu_process.GetState(), lldb.eStateExited)
        self.assertEqual(cpu_process.GetExitStatus(), 0)

    def test_mock_gpu_first_breakpoint_hit(self):
        """
        Test that we can hit the first breakpoint on the cpu target,
        Making sure we handle the GPUActions on the first stop-reply.
        """
        self.common_setup()

        self.select_cpu()
        self.expect(
            "breakpoint list --internal",
            patterns=[r"name = 'gpu_first_stop'.*hit count = 1"],
        )

    def test_mock_gpu_lane_and_simd_ids(self):
        """
        Test that a GPU thread reports the lane and SIMD group it belongs to,
        and that a CPU thread reports neither.
        """
        self.common_setup()

        # Continue to the breakpoint after GPU is initialized.
        lldbutil.continue_to_source_breakpoint(
            self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )

        # ProcessMockGPU::UpdateThreads() creates a single thread with these
        # values, so they should come back with these values
        self.select_gpu()
        gpu_thread = self.gpu_process.GetThreadAtIndex(0)
        self.assertTrue(gpu_thread.IsValid())
        self.assertEqual(gpu_thread.GetThreadID(), 3456)
        self.assertEqual(gpu_thread.GetLaneID(), 0)
        self.assertEqual(gpu_thread.GetSIMD(), 1)

        # A CPU thread has no lane or SIMD group, so both should come back
        # invalid.
        self.select_cpu()
        cpu_thread = self.cpu_process.GetThreadAtIndex(0)
        self.assertTrue(cpu_thread.IsValid())
        self.assertEqual(cpu_thread.GetLaneID(), lldb.LLDB_INVALID_LANE_ID)
        self.assertEqual(cpu_thread.GetSIMD(), lldb.LLDB_INVALID_SIMD_ID)

    def test_mock_gpu_vcont_step_until_active(self):
        self.common_setup()
        lldbutil.continue_to_source_breakpoint(
            self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )

        self.select_gpu()
        thread = self.gpu_process.GetThreadAtIndex(0)
        self.assertTrue(thread.IsValid())
        self.assertFalse(thread.IsActive())
        tid = thread.GetThreadID()
        self.expect(
            "process plugin packet send 'vCont?'",
            patterns=[r"response: vCont(?:;[^;\n]+)*;v(?:;|\n)"],
        )

        for action in (
            "v",
            "v:0",
            "v:-1",
            f"v:{tid:x}junk",
            f"v:{tid:x};c:{tid:x}junk",
            f"c:{tid:x};v:0",
        ):
            self.expect(
                f"process plugin packet send 'vCont;{action}'",
                patterns=[r"response: E03(?:;|\n)"],
            )

        pid = self.gpu_process.GetProcessID()
        for thread_id in (f"{tid:x}", f"p{pid:x}.{tid:x}"):
            self.expect(
                f"process plugin packet send 'vCont;v:{thread_id}'",
                patterns=[rf"response: T[0-9a-f]{{2}}thread:{tid:x};.*reason:trace;"],
            )
            self.assertNotIn("inactive:1;", self.res.GetOutput())

    def test_mock_gpu_vcont_mixed_actions(self):
        self.common_setup(multi_thread=True)
        lldbutil.continue_to_source_breakpoint(
            self, self.cpu_process, CPU_AFTER_BREAKPOINT_COMMENT, self.source_spec
        )
        self.select_gpu()

        self.assertEqual(self.gpu_process.GetNumThreads(), 3)
        inactive1, inactive2, active = list(self.gpu_process)
        self.assertFalse(inactive1.IsActive())
        self.assertFalse(inactive2.IsActive())
        self.assertTrue(active.IsActive())
        first_tid = inactive1.GetThreadID()
        second_tid = inactive2.GetThreadID()
        active_tid = active.GetThreadID()
        first_pc = inactive1.GetFrameAtIndex(0).GetPC()
        second_pc = inactive2.GetFrameAtIndex(0).GetPC()
        active_pc = active.GetFrameAtIndex(0).GetPC()

        for actions, stop_tid, active_thread_pc in (
            (f"v:{first_tid:x};v:{active_tid:x}", active_tid, active_pc),
            (f"v:{first_tid:x};s:{active_tid:x}", active_tid, active_pc + 1),
            (f"v:{first_tid:x};c:{active_tid:x}", first_tid, active_pc + 1),
            (f"c:{active_tid:x};v:{second_tid:x}", second_tid, active_pc + 1),
        ):
            self.expect(
                f"process plugin packet send 'vCont;{actions}'",
                patterns=[
                    rf"response: T[0-9a-f]{{2}}thread:{stop_tid:x};"
                    rf".*;thread-pcs:{first_pc:016x},{second_pc:016x},"
                    rf"{active_thread_pc:016x};.*reason:trace;"
                ],
            )
            self.assertNotIn("inactive:1;", self.res.GetOutput())

    def test_mock_gpu_requested_symbols(self):
        """
        Test that lldb sends the plug-in each symbol it asks for once, with its
        load address, and doesn't send names that don't resolve.
        """
        log_file = self.getBuildArtifact("packets.log")
        self.runCmd(f"log enable -f {log_file} gdb-remote packets")
        self.addTearDownHook(lambda: self.runCmd("log disable gdb-remote packets"))
        self.build()
        target, _, _, _ = lldbutil.run_to_source_breakpoint(
            self, CPU_BEFORE_BREAKPOINT_COMMENT, lldb.SBFileSpec(SOURCE_FILE, False)
        )

        # The plug-in's initialize actions ask for "gpu_shlib_load", before
        # lldb knows where the executable is loaded, and for
        # "invalid_name_that_wont_be_found". Its reply to "gpu_shlib_load"
        # asks for "gpu_kernel".
        expected = []
        for name in ("gpu_shlib_load", "gpu_kernel"):
            symbols = target.FindSymbols(name)
            self.assertEqual(symbols.GetSize(), 1, f'one symbol is named "{name}"')
            address = symbols.GetContextAtIndex(0).GetSymbol().GetStartAddress()
            expected.append((name, address.GetLoadAddress(target)))
        self.assertEqual(get_sent_symbols(log_file), expected)
