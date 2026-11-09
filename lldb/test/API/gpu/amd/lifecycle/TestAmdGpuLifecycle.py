"""
Tests for how the GPU target follows the native process's lifecycle.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from amdgpu_testcase import *

SOURCE = "lifecycle.hip"
GPU_BREAKPOINT = "// GPU BREAKPOINT"


class AmdGpuLifecycleTestCase(AmdGpuTestCaseBase):
    def stop_at_gpu_breakpoint(self) -> lldb.SBListener:
        """Run until the waves stop at the GPU breakpoint, then stop the CPU."""
        self.build()
        threads = self.run_to_gpu_breakpoint(SOURCE, GPU_BREAKPOINT)
        self.assertTrue(threads, "GPU should be stopped at the breakpoint")
        listener = self.dbg.GetListener()
        self.stop_cpu_if_running(listener)
        return listener

    def continue_cpu_to_exit(self, listener: lldb.SBListener):
        """Continue the CPU process and check that the kernel ran to its end:
        the program exits with 0 only if the kernel wrote the right values."""
        cpu_process = self.cpu_process
        self.select_cpu()
        self.runCmd("c")
        lldbutil.expect_state_changes(
            self, listener, cpu_process, [lldb.eStateRunning, lldb.eStateExited]
        )
        self.assertEqual(cpu_process.GetExitStatus(), 0)

    def launch(self, args) -> lldb.SBProcess:
        """Launch the program with args, which returns at its first stop."""
        self.build()
        target = self.dbg.CreateTarget(self.getBuildArtifact("a.out"))
        launch_info = target.GetLaunchInfo()
        launch_info.SetArguments(args, True)
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        process = target.Launch(launch_info, error)
        self.assertSuccess(error)
        return process

    def continue_to_gpu_breakpoint_after_exec(self, gpu_bkpt_id, old_gpu_process):
        """Continue the CPU process, stopped at an exec, until the new program
        image gets a new GPU process in the same GPU target, then continue
        until the breakpoint set before the exec is hit."""
        self.continue_to_gpu_target_creation()
        self.assertNotEqual(
            self.gpu_process.GetUniqueID(), old_gpu_process.GetUniqueID()
        )
        self.select_gpu()
        threads = self.continue_to_gpu_breakpoint(gpu_bkpt_id)
        self.assertTrue(threads, "GPU should stop at the breakpoint after the exec")

    def test_program_exit_detaches_stopped_gpu_process_with_breakpoint(self):
        """Test that lldb detaches from a stopped GPU process with a breakpoint
        when the CPU process exits. The GPU server is still up for that, and
        removing the breakpoint first succeeds without the native process."""
        self.launch([])
        # The launch stops once the GPU target is connected. The breakpoint is
        # in a kernel that this run doesn't launch, so the GPU process stays
        # stopped with a breakpoint in it.
        gpu_process = self.gpu_process
        bkpt = self.gpu_target.BreakpointCreateBySourceRegex(
            r"\*started = 1;", lldb.SBFileSpec(SOURCE)
        )
        self.assertGreater(bkpt.GetNumResolvedLocations(), 0)

        self.select_cpu()
        cpu_process = self.cpu_process
        while cpu_process.GetState() != lldb.eStateExited:
            self.assertSuccess(cpu_process.Continue())
        self.wait_for_state(gpu_process, lldb.eStateDetached)

    def test_gpu_detach_resumes_waves(self):
        """Test that detaching from the GPU resumes the stopped waves and
        leaves the CPU process under the debugger."""
        listener = self.stop_at_gpu_breakpoint()

        gpu_process = self.gpu_process
        self.assertSuccess(gpu_process.Detach())
        self.assertState(gpu_process.GetState(), lldb.eStateDetached)
        self.assertState(self.cpu_process.GetState(), lldb.eStateStopped)

        self.continue_cpu_to_exit(listener)

    def test_gpu_kill_detaches(self):
        """Test that killing the GPU process detaches from it instead, since
        the CPU process owns the program and the AMD GPU plug-in keeps the
        default kill_should_detach. The detach resumes the stopped waves."""
        listener = self.stop_at_gpu_breakpoint()

        gpu_process = self.gpu_process
        self.assertSuccess(gpu_process.Kill())
        self.assertState(gpu_process.GetState(), lldb.eStateDetached)
        self.assertState(self.cpu_process.GetState(), lldb.eStateStopped)

        self.continue_cpu_to_exit(listener)

    def test_cpu_kill_detaches_gpu(self):
        """Test that killing the CPU process detaches from the GPU first."""
        self.stop_at_gpu_breakpoint()

        gpu_process = self.gpu_process
        cpu_process = self.cpu_process
        self.assertSuccess(cpu_process.Kill())
        self.assertState(gpu_process.GetState(), lldb.eStateDetached)
        self.assertState(cpu_process.GetState(), lldb.eStateExited)

    def test_rerun_hits_gpu_breakpoint_again(self):
        """Test that running the program again reuses the GPU target, so the
        breakpoint set on it in the first run is hit again, as in ROCgdb. The
        code object that the new run loads again isn't added a second time."""
        self.stop_at_gpu_breakpoint()
        gpu_target = self.gpu_target
        gpu_bkpt = gpu_target.GetBreakpointAtIndex(0)
        self.assertSuccess(self.cpu_process.Kill())

        # As in the first run, the launch stops once the GPU target is
        # connected.
        self.setAsync(False)
        cpu_target = self.cpu_target
        launch_info = cpu_target.GetLaunchInfo()
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        cpu_target.Launch(launch_info, error)
        self.assertSuccess(error)
        self.assertEqual(self.dbg.GetNumTargets(), 2)
        self.assertTrue(self.gpu_target == gpu_target)

        self.select_gpu()
        threads = self.continue_to_gpu_breakpoint(gpu_bkpt.GetID())
        self.assertTrue(threads, "GPU should stop at the breakpoint again")
        modules = [
            gpu_target.GetModuleAtIndex(i) for i in range(gpu_target.GetNumModules())
        ]
        for i, module in enumerate(modules):
            self.assertNotIn(module, modules[i + 1 :], f"{module} is listed twice")

    def test_attach_stops_waves_and_detach_resumes_them(self):
        """Test that attaching to a program whose kernel is running creates
        the GPU target with the waves stopped, as in ROCgdb. Then release the
        kernel and detach, which detaches from the GPU first, after which the
        program finishes on its own."""
        self.build()
        exe = self.getBuildArtifact("a.out")
        ready_file = self.getBuildArtifact("ready.txt")
        result_file = self.getBuildArtifact("result.txt")
        popen = self.spawnSubprocess(exe, ["spin", ready_file, result_file])
        lldbutil.wait_for_file_on_target(self, ready_file)

        target = self.dbg.CreateTarget(exe)
        error = lldb.SBError()
        target.AttachToProcessWithID(self.dbg.GetListener(), popen.pid, error)
        self.assertSuccess(error)
        self.assertEqual(self.dbg.GetNumTargets(), 2)
        frame = self.gpu_process.GetThreadAtIndex(0).GetFrameAtIndex(0)
        self.assertIn("spin_kernel", frame.GetFunctionName())

        # Release the kernel, as ROCgdb's "set var g_release = 1" would.
        gpu_target = self.gpu_target
        release = gpu_target.FindSymbols("g_release")[0].GetSymbol()
        address = release.GetStartAddress().GetLoadAddress(gpu_target)
        self.gpu_process.WriteMemory(address, (1).to_bytes(4, "little"), error)
        self.assertSuccess(error)

        # Detaching from the process detaches from the GPU first, which resumes
        # the waves.
        self.assertSuccess(self.cpu_process.Detach())
        result = lldbutil.wait_for_file_on_target(self, result_file)
        self.assertEqual(result.strip(), "released")

    def test_exec_debugs_new_image(self):
        """Test that after an exec, a new GPU process of the same GPU target
        debugs the new program image, where the breakpoint set before the exec
        is hit."""
        self.launch(["exec"])
        # The launch stops once the GPU target is connected.
        self.assertEqual(self.dbg.GetNumTargets(), 2)
        first_gpu_process = self.gpu_process
        gpu_bkpt_id = self.set_gpu_source_breakpoint(SOURCE, GPU_BREAKPOINT)

        # The first image execs before it runs a kernel, and lldb detaches from
        # its GPU process.
        self.setAsync(True)
        listener = self.dbg.GetListener()
        self.select_cpu()
        self.runCmd("c")
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateRunning, lldb.eStateStopped]
        )
        self.assertStopReason(
            self.cpu_process.GetSelectedThread().GetStopReason(), lldb.eStopReasonExec
        )
        self.wait_for_state(first_gpu_process, lldb.eStateDetached)
        self.continue_to_gpu_breakpoint_after_exec(gpu_bkpt_id, first_gpu_process)

    def test_exec_from_launcher_debugs_gpu(self):
        """Test that a program that execs before it uses the GPU, as a launcher
        does, gets a GPU target for the new program image."""
        process = self.launch(["launcher"])
        # The launch returns at the exec, before any GPU code is loaded.
        self.assertStopReason(
            process.GetSelectedThread().GetStopReason(), lldb.eStopReasonExec
        )
        self.assertEqual(self.dbg.GetNumTargets(), 1)

        self.continue_to_gpu_target_creation()
        gpu_bkpt_id = self.set_gpu_source_breakpoint(SOURCE, GPU_BREAKPOINT)
        self.select_gpu()
        threads = self.continue_to_gpu_breakpoint(gpu_bkpt_id)
        self.assertTrue(threads, "GPU should stop at the breakpoint after the exec")

    def test_gpu_target_delete_keeps_cpu_process(self):
        """Test that deleting the GPU target detaches from the GPU only."""
        listener = self.stop_at_gpu_breakpoint()

        self.assertTrue(self.dbg.DeleteTarget(self.gpu_target))
        self.assertEqual(self.dbg.GetNumTargets(), 1)

        self.continue_cpu_to_exit(listener)
