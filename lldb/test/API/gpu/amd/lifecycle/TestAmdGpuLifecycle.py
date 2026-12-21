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

    def test_attach_then_continue(self):
        """Test that attaching to a program whose kernel is running stops its
        waves, and that they run again when the program continues."""
        self.build()
        exe = self.getBuildArtifact("a.out")
        ready_file = self.getBuildArtifact("ready")
        done_file = self.getBuildArtifact("done")
        popen = self.spawnSubprocess(exe, ["spin", ready_file, done_file])
        lldbutil.wait_for_file_on_target(self, ready_file, max_attempts=8)

        target = self.dbg.CreateTarget(exe)
        error = lldb.SBError()
        target.AttachToProcessWithID(self.dbg.GetListener(), popen.pid, error)
        self.assertSuccess(error)
        self.assertEqual(self.dbg.GetNumTargets(), 2)

        gpu_process = self.gpu_process
        self.assertEqual(gpu_process.GetNumThreads(), 4 * 64)
        for thread in gpu_process:
            self.assertIn("spin_kernel", thread.GetFrameAtIndex(0).GetFunctionName())
        thread = gpu_process.GetSelectedThread()
        self.assertEqual(thread.GetStopReason(), lldb.eStopReasonSignal)

        gpu_target = self.gpu_target
        release = gpu_target.FindSymbols("g_release")[0].GetSymbol()
        address = release.GetStartAddress().GetLoadAddress(gpu_target)
        gpu_process.WriteMemory(address, (1).to_bytes(4, "little"), error)
        self.assertSuccess(error)

        # Continuing the attached GPU also lets the host observe completion.
        self.setAsync(True)
        listener = self.dbg.GetListener()
        self.assertSuccess(gpu_process.Continue())
        lldbutil.expect_state_changes(self, listener, gpu_process, [lldb.eStateRunning])
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateRunning]
        )
        lldbutil.wait_for_file_on_target(self, done_file)

    def test_gpu_target_delete_keeps_cpu_process(self):
        """Test that deleting the GPU target detaches from the GPU only."""
        listener = self.stop_at_gpu_breakpoint()

        self.assertTrue(self.dbg.DeleteTarget(self.gpu_target))
        self.assertEqual(self.dbg.GetNumTargets(), 1)

        self.continue_cpu_to_exit(listener)
