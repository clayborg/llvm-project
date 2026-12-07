import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase


class TestNVGPUThreadActivity(NVGPUTestCaseBase):
    def run_to_divergent_store(self):
        """Stop the GPU at the store that only the odd threads of the warp
        execute."""
        source = "activity.cu"
        self.build()
        # The program loads this from its working directory.
        lldbutil.install_to_target(self, self.getBuildArtifact("loaded.fatbin"))
        breakpoint = self.run_to_gpu_line(source, "// divergent store")
        self.select_gpu()
        self.assert_gpu_stop_at_breakpoint(breakpoint)

    def test_divergent_branch(self):
        """Report the threads that skip a branch as inactive."""
        self.run_to_divergent_store()
        activity = {
            self.thread_coords(thread)[1][0]: thread.IsActive()
            for thread in self.gpu_process.threads
        }
        self.assertEqual(activity, {x: x % 2 == 1 for x in range(32)})

    def test_module_load(self):
        """Module-load stops report all threads active, and reject stale
        register reads, and reads and writes of a thread's memory."""
        self.run_to_divergent_store()
        # The kernel's parameter is in parameter memory.
        thread = self.gpu_process.GetSelectedThread()
        address = self.variable_address(thread.GetFrameAtIndex(0), "output")
        self.assertIn(
            False,
            [thread.IsActive() for thread in self.gpu_process.threads],
            "no thread is inactive at the divergent store, so none can go stale",
        )
        # Set only now: the setting also applies to the CPU, which would stop
        # at each library it loads before this point.
        self.runCmd("settings set target.process.stop-on-sharedlibrary-events 1")
        self.addTearDownHook(
            lambda: self.runCmd(
                "settings set target.process.stop-on-sharedlibrary-events 0"
            )
        )
        # The module load after the kernel lists the same threads again.
        self.continue_gpu_until_stop_reason(lldb.eStopReasonDynamicLoader)
        self.assertEqual(
            [thread.IsActive() for thread in self.gpu_process.threads], [True] * 32
        )
        # The PC remains readable while the GPU is running.
        frame = self.gpu_process.threads[0].frame[0]
        self.assertNotEqual(frame.GetPC(), lldb.LLDB_INVALID_ADDRESS)
        for name in ("R0", "threadIdx"):
            self.assertFalse(frame.FindRegister(name).GetError().Success(), name)
        # A thread's coordinates are those of the last real stop, where
        # another thread may be by now, so a read or a write of its memory
        # fails, whatever the address.
        self.gpu_process.SetSelectedThread(self.gpu_process.threads[0])
        for space in ("param", "shared", "local", "generic"):
            self.expect(
                f"memory read -p {space} --format x --size 4 -c 1 {address:#x}",
                error=True,
                substrs=[f"memory read failed for {address:#x}"],
            )
            self.expect(
                f"memory write -p {space} -s 4 {address:#x} 0",
                error=True,
                substrs=[f"address space '{space}' requires a current CUDA thread"],
            )
