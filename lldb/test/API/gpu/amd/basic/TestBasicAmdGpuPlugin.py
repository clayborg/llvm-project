"""
Basic tests for the AMDGPU plugin.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from amdgpu_testcase import *

SHADOW_THREAD_NAME = "AMD Native Shadow Thread"


class BasicAmdGpuTestCase(AmdGpuTestCaseBase):
    def test_gpu_target_created_on_demand(self):
        """Test that we create the gpu target automatically."""
        self.build()

        # There should be no targets before we run the program.
        self.assertEqual(self.dbg.GetNumTargets(), 0, "There are no targets")

        target = self.createTestTarget()
        process = target.LaunchSimple(None, None, self.get_process_working_directory())
        self.assertTrue(process.IsValid(), "Process is valid")

        # The GPU target should be created after launch. The GPU plugin
        # stops the CPU when GPU modules are loaded (auto_resume_native=false).
        self.assertEqual(self.dbg.GetNumTargets(), 2, "There are two targets")

        # Make sure the GPU target has the default thread.
        gpu_thread = self.gpu_process.GetThreadAtIndex(0)
        self.assertEqual(
            gpu_thread.GetName(), SHADOW_THREAD_NAME, "GPU thread has the right name"
        )

        # The target should have the triple set correctly.
        self.assertIn("amdgcn-amd-amdhsa", self.gpu_target.GetTriple())

    def test_gpu_breakpoint_hit(self):
        """Test that we can hit a breakpoint on the gpu target."""
        self.build()

        # GPU breakpoint should get hit by at least one thread.
        source = "hello_world.hip"
        gpu_threads = self.run_to_gpu_breakpoint(source, "// GPU BREAKPOINT")
        self.assertNotEqual(None, gpu_threads, "GPU should be stopped at breakpoint")

    def test_gpu_breakpoint_stops_all_waves(self):
        """Test that a breakpoint stop interrupts every running GPU wave."""
        self.build()

        source = "hello_world.hip"
        breakpoint_threads = self.run_to_gpu_breakpoint(
            source, "// ALL WAVES STOP BREAKPOINT"
        )
        self.assertTrue(breakpoint_threads)
        self.assertIn(
            self.gpu_process.GetSelectedThread().GetThreadID(),
            [thread.GetThreadID() for thread in breakpoint_threads],
            "selected thread should be the wave that hit the breakpoint",
        )

        wave_threads = [
            self.gpu_process.GetThreadAtIndex(index)
            for index in range(self.gpu_process.GetNumThreads())
            if self.gpu_process.GetThreadAtIndex(index).GetName() != SHADOW_THREAD_NAME
        ]
        # Two blocks of 64 work items are two waves of 64 lanes.
        self.assertEqual(2, len(wave_threads))
        for thread in wave_threads:
            self.assertEqual(64, thread.GetNumLanes())
            self.assertEqual(
                (1 << 64) - 1,
                thread.GetActiveLaneMask(),
                "all lanes should be active after every wave is stopped",
            )

    def test_gpu_basic_step_over(self):
        """Test that a GPU thread can step over a source line."""
        self.build()

        source = "hello_world.hip"
        gpu_threads = self.run_to_gpu_breakpoint(source, "// GPU BREAKPOINT")
        self.assertNotEqual(None, gpu_threads, "GPU should be stopped at breakpoint")
        self.step_over_gpu_thread(
            gpu_threads[0], line_number(source, "// GPU STEP OVER")
        )

    def test_gpu_step_over_while_cpu_running(self):
        """Test that a GPU thread can step while the CPU process is running."""
        self.build()
        source = "hello_world.hip"
        gpu_threads = self.run_to_gpu_breakpoint(source, "// GPU BREAKPOINT")
        self.assertTrue(gpu_threads, "GPU should be stopped at breakpoint")
        self.assertState(self.cpu_process.GetState(), lldb.eStateRunning)
        thread = gpu_threads[0]
        listener = self.dbg.GetListener()
        # Do not use prepare_for_gpu_step(), which stops the CPU process.
        self.dbg.SetSelectedTarget(self.gpu_target)
        self.assertTrue(self.gpu_process.SetSelectedThread(thread))
        error = lldb.SBError()
        thread.StepOver(lldb.eOnlyDuringStepping, error)
        self.assertSuccess(error, "step GPU thread while CPU process is running")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        self.assertEqual(lldb.eStopReasonPlanComplete, thread.GetStopReason())
        self.assertEqual(
            line_number(source, "// GPU STEP OVER"),
            thread.GetFrameAtIndex(0).GetLineEntry().GetLine(),
        )

    def test_gpu_all_thread_resume_preserves_stepped_lane(self):
        """Select a non-first lane and step it, then perform a default
        all-thread continue to a later breakpoint. The lane is still active
        there, so it must stay selected rather than falling back to the
        wave's first lane."""
        self.build()

        source = "hello_world.hip"
        gpu_threads = self.run_to_gpu_breakpoint(source, "// GPU BREAKPOINT")
        self.assertEqual(1, len(gpu_threads))
        wave = gpu_threads[0]
        self.assertGreater(wave.GetNumLanes(), 1)

        listener = self.prepare_for_gpu_step()
        self.select_lane(wave, 1)

        error = lldb.SBError()
        wave.StepInstruction(False, error)
        self.assertSuccess(error, "step one GPU instruction")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        self.assertEqual(lldb.eStopReasonPlanComplete, wave.GetStopReason())
        self.assertEqual(
            wave.GetThreadID(), self.gpu_process.GetSelectedThread().GetThreadID()
        )
        self.assertEqual(1, wave.GetSelectedLane())

        next_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// GPU BREAKPOINT AFTER"
        )
        stopped_threads = self.continue_gpu_to_breakpoint(next_breakpoint_id)
        self.assertTrue(stopped_threads)
        self.assertEqual(
            wave.GetThreadID(), self.gpu_process.GetSelectedThread().GetThreadID()
        )
        self.assertEqual(1, wave.GetSelectedLane())
        self.assertTrue(wave.IsActive())

    def test_gpu_step_over_divergent_lane(self):
        """Test that stepping follows the selected lane through divergence."""
        self.build()

        source = "hello_world.hip"
        gpu_threads = self.run_to_gpu_breakpoint(source, "// DIVERGENT STEP")
        self.assertNotEqual(None, gpu_threads, "GPU should be stopped at breakpoint")

        wave = self.select_lane(gpu_threads[0], 0)
        idx = wave.GetFrameAtIndex(0).FindVariable("idx").GetValueAsUnsigned()
        self.assertEqual(0, idx)
        self.assertTrue(wave.IsActive())

        # The wave executes the nonzero branch first, where lane 0 is inactive.
        # Stepping lane 0 must continue until its own branch is active.
        self.step_over_gpu_thread(wave, line_number(source, "// LANE ZERO BRANCH"))
        self.assertEqual(0, wave.GetSelectedLane())
        self.assertTrue(wave.IsActive())

    def test_gpu_thread_specific_breakpoint_stops_wave_in_other_lanes(self):
        """Test that a breakpoint for a wave stops it when its active lanes hit
        the breakpoint, even while the selected lane is inactive, and selects
        a lane that hit it."""
        self.build()

        source = "hello_world.hip"
        target = lldbutil.run_to_breakpoint_make_target(self)
        launch_info = target.GetLaunchInfo()
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        process = target.Launch(launch_info, error)
        self.assertTrue(process, "Could not create a valid process")
        self.assertSuccess(error, "launch process")
        self.assertTrue(self.gpu_target.IsValid(), "GPU target should be created")

        divergent_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// DIVERGENT STEP"
        )
        nonzero_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// NONZERO LANE BRANCH"
        )
        gpu_threads = self.continue_to_gpu_breakpoint(divergent_breakpoint_id)
        self.assertTrue(gpu_threads)

        wave = self.select_lane(gpu_threads[0], 0)
        self.assertTrue(wave.IsActive())

        nonzero_breakpoint = self.gpu_target.FindBreakpointByID(nonzero_breakpoint_id)
        self.assertTrue(nonzero_breakpoint.IsValid())
        self.assertGreater(nonzero_breakpoint.GetNumLocations(), 0)
        nonzero_breakpoint.SetThreadID(wave.GetThreadID())
        self.assertEqual(wave.GetThreadID(), nonzero_breakpoint.GetThreadID())

        # Lane 0 is inactive while the wave executes the nonzero branch, but
        # the other lanes of the wave hit the wave's breakpoint there.
        self.prepare_for_gpu_step()
        self.setAsync(False)
        error = lldb.SBError()
        wave.StepOver(lldb.eOnlyDuringStepping, error)
        self.assertSuccess(error, "step lane 0")
        self.assertEqual(lldb.eStopReasonBreakpoint, wave.GetStopReason())
        self.assertEqual(
            line_number(source, "// NONZERO LANE BRANCH"),
            wave.GetFrameAtIndex(0).GetLineEntry().GetLine(),
        )
        self.assertFalse(wave.GetActiveLaneMask() & 1, "lane 0 is inactive")
        self.assertEqual(1, wave.GetSelectedLane())
        self.assertIn("with lanes [1-12]", wave.GetStopDescription(256))

    def _step_lane_zero_to_nonzero_branch_breakpoint(self):
        """Step lane 0 until the active nonzero lanes hit a breakpoint."""
        self.build()

        source = "hello_world.hip"
        target = lldbutil.run_to_breakpoint_make_target(self)
        launch_info = target.GetLaunchInfo()
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        process = target.Launch(launch_info, error)
        self.assertTrue(process, "Could not create a valid process")
        self.assertSuccess(error, "launch process")
        self.assertTrue(self.gpu_target.IsValid(), "GPU target should be created")

        divergent_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// DIVERGENT STEP"
        )
        nonzero_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// NONZERO LANE BRANCH"
        )
        sentinel_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// GPU BREAKPOINT"
        )
        gpu_threads = self.continue_to_gpu_breakpoint(divergent_breakpoint_id)
        self.assertTrue(gpu_threads)

        listener = self.prepare_for_gpu_step()
        self.setAsync(False)
        wave = self.select_lane(gpu_threads[0], 0)
        self.assertTrue(wave.IsActive())

        error = lldb.SBError()
        wave.StepOver(lldb.eOnlyDuringStepping, error)
        self.assertSuccess(error, "step lane 0 to the divergent breakpoint")

        # Lane 0 is inactive in the nonzero branch, so the breakpoint stop
        # selects a lane that hit it.
        self.assertFalse(wave.GetActiveLaneMask() & 1, "lane 0 is inactive")
        self.assertNotEqual(0, wave.GetSelectedLane())
        self.assertTrue(wave.IsActive())
        self.assertEqual(
            wave.GetThreadID(), self.gpu_process.GetSelectedThread().GetThreadID()
        )
        self.expect(
            "process plugin packet send qC",
            substrs=[f"response: QC{wave.GetThreadID():x}"],
        )
        breakpoint_threads = lldbutil.get_threads_stopped_at_breakpoint_id(
            self.gpu_process, nonzero_breakpoint_id
        )
        self.assertTrue(
            breakpoint_threads,
            "the nonzero branch breakpoint should interrupt the step",
        )
        return (
            source,
            wave,
            breakpoint_threads,
            sentinel_breakpoint_id,
        )

    def _step_selected_lane_from_nonzero_branch_breakpoint(self):
        active_thread = self.gpu_process.GetSelectedThread()
        self.assertTrue(active_thread.IsActive())
        self.assertEqual(lldb.eStopReasonBreakpoint, active_thread.GetStopReason())

        before_pc = active_thread.GetFrameAtIndex(0).GetPC()
        listener = self.prepare_for_gpu_step()
        error = lldb.SBError()
        active_thread.StepInstruction(False, error)
        self.assertSuccess(error, "step the active nonzero lane")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        self.assertEqual(
            active_thread.GetThreadID(),
            self.gpu_process.GetSelectedThread().GetThreadID(),
        )
        self.assertEqual(lldb.eStopReasonPlanComplete, active_thread.GetStopReason())
        self.assertNotEqual(before_pc, active_thread.GetFrameAtIndex(0).GetPC())

    def test_gpu_continue_from_breakpoint_while_stepped_lane_inactive(self):
        """Lane 0 starts a step, becomes inactive while the wave executes the
        nonzero branch, and is interrupted by that branch's breakpoint.
        Continuing from the breakpoint without deleting it must step the wave
        past the breakpoint, finish lane 0's original step and select lane 0
        again."""
        source, wave, _, _ = self._step_lane_zero_to_nonzero_branch_breakpoint()

        self.setAsync(True)
        listener = self.dbg.GetListener()
        error = self.gpu_process.Continue()
        self.assertSuccess(error, "continue the interrupted GPU step")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        self.setAsync(False)

        self.assertState(self.gpu_process.GetState(), lldb.eStateStopped)
        self.assertEqual(lldb.eStopReasonPlanComplete, wave.GetStopReason())
        self.assertEqual(
            wave.GetThreadID(), self.gpu_process.GetSelectedThread().GetThreadID()
        )
        self.assertEqual(0, wave.GetSelectedLane())
        self.assertTrue(wave.IsActive())
        self.assertEqual(
            line_number(source, "// LANE ZERO BRANCH"),
            wave.GetFrameAtIndex(0).GetLineEntry().GetLine(),
        )

    def test_gpu_step_from_breakpoint_while_other_lane_step_pending(self):
        """Lane 0 starts a step and is inactive when the nonzero branch hits a
        breakpoint. An instruction step of the selected active nonzero lane
        must take priority and complete in that lane rather than allowing
        lane 0's older step plan to control the stop."""
        _, wave, _, _ = self._step_lane_zero_to_nonzero_branch_breakpoint()
        self._step_selected_lane_from_nonzero_branch_breakpoint()
        self.assertFalse(wave.GetActiveLaneMask() & 1, "lane 0 is inactive")
        self.assertNotEqual(0, wave.GetSelectedLane())

    def test_gpu_source_step_of_other_lane_replaces_interrupted_step(self):
        """Lane 0 starts a source step and becomes inactive when the nonzero
        branch hits a breakpoint. Source-stepping the selected nonzero lane
        follows that lane past lane 0's branch to its next line. A wave has
        one plan stack, so lane 0's interrupted step is then stale and
        dropped, as ROCgdb cancels it: continuing runs to a later
        breakpoint."""
        source, wave, _, sentinel_breakpoint_id = (
            self._step_lane_zero_to_nonzero_branch_breakpoint()
        )
        self.gpu_target.FindBreakpointByID(sentinel_breakpoint_id).SetEnabled(False)
        later_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// GPU BREAKPOINT AFTER"
        )

        nonzero_lane = wave.GetSelectedLane()
        self.assertTrue(wave.IsActive())
        self.assertEqual(lldb.eStopReasonBreakpoint, wave.GetStopReason())

        listener = self.prepare_for_gpu_step()
        error = lldb.SBError()
        wave.StepOver(lldb.eOnlyDuringStepping, error)
        self.assertSuccess(error, "source-step the selected nonzero lane")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        self.assertEqual(
            wave.GetThreadID(), self.gpu_process.GetSelectedThread().GetThreadID()
        )
        self.assertEqual(lldb.eStopReasonPlanComplete, wave.GetStopReason())
        self.assertEqual(nonzero_lane, wave.GetSelectedLane())
        self.assertTrue(wave.IsActive())
        self.assertGreater(
            wave.GetFrameAtIndex(0).GetLineEntry().GetLine(),
            line_number(source, "// NONZERO LANE BRANCH"),
        )

        listener = self.dbg.GetListener()
        error = self.gpu_process.Continue()
        self.assertSuccess(error, "continue")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        self.setAsync(False)

        self.assertTrue(
            lldbutil.get_threads_stopped_at_breakpoint_id(
                self.gpu_process, later_breakpoint_id
            ),
            "no step is pending, so the wave runs to the later breakpoint",
        )

    def test_gpu_continue_pending_step_after_stepping_breakpoint_lane(self):
        """Lane 0's source step is interrupted while inactive by a breakpoint
        in the nonzero branch. After instruction-stepping the selected active
        lane past that breakpoint, continuing must complete lane 0's pending
        step, in lane 0, before reaching the later sentinel breakpoint."""
        _, wave, _, sentinel_breakpoint_id = (
            self._step_lane_zero_to_nonzero_branch_breakpoint()
        )
        self._step_selected_lane_from_nonzero_branch_breakpoint()
        self.assertFalse(wave.GetActiveLaneMask() & 1, "lane 0 is inactive")

        self.setAsync(True)
        listener = self.dbg.GetListener()
        error = self.gpu_process.Continue()
        self.assertSuccess(error, "continue lane 0's pending step")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        self.setAsync(False)

        self.assertFalse(
            lldbutil.get_threads_stopped_at_breakpoint_id(
                self.gpu_process, sentinel_breakpoint_id
            ),
            "lane 0's step should complete before the sentinel breakpoint",
        )
        self.assertEqual(lldb.eStopReasonPlanComplete, wave.GetStopReason())
        self.assertEqual(
            wave.GetThreadID(), self.gpu_process.GetSelectedThread().GetThreadID()
        )
        self.assertEqual(0, wave.GetSelectedLane())

    def test_gpu_resume_to_next_breakpoint(self):
        """Test that resuming GPU threads can hit a later breakpoint."""
        self.build()

        source = "hello_world.hip"
        target = lldbutil.run_to_breakpoint_make_target(self)
        launch_info = target.GetLaunchInfo()
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        process = target.Launch(launch_info, error)
        self.assertTrue(process, "Could not create a valid process")
        self.assertFalse(error.Fail(), "Process launch failed: %s" % error.GetCString())
        self.assertTrue(self.gpu_target.IsValid(), "GPU target should be created")

        first_bkpt_id = self.set_gpu_source_breakpoint(source, "// GPU BREAKPOINT")
        next_bkpt_id = self.set_gpu_source_breakpoint(source, "// GPU BREAKPOINT AFTER")

        gpu_threads = self.continue_to_gpu_breakpoint(first_bkpt_id)
        self.assertNotEqual(None, gpu_threads, "GPU should be stopped at breakpoint")

        gpu_threads = self.continue_gpu_to_breakpoint(next_bkpt_id)
        self.assertNotEqual(None, gpu_threads, "GPU should hit next breakpoint")

    def test_gpu_continue_selects_active_lane(self):
        """Continue all lanes from a divergence point until the nonzero branch
        hits a breakpoint while lane 0 is inactive. With no explicit lane in
        the resume action, the server must select an active lane from the
        stopped wave rather than retaining inactive lane 0."""
        self.build()

        source = "hello_world.hip"
        target = lldbutil.run_to_breakpoint_make_target(self)
        launch_info = target.GetLaunchInfo()
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        process = target.Launch(launch_info, error)
        self.assertTrue(process, "Could not create a valid process")
        self.assertSuccess(error, "launch process")
        self.assertTrue(self.gpu_target.IsValid(), "GPU target should be created")

        divergent_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// DIVERGENT STEP"
        )
        nonzero_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// NONZERO LANE BRANCH"
        )
        self.continue_to_gpu_breakpoint(divergent_breakpoint_id)

        gpu_threads = self.continue_gpu_to_breakpoint(nonzero_breakpoint_id)
        self.assertTrue(gpu_threads, "nonzero lanes should hit the breakpoint")
        self.assertTrue(self.gpu_process.GetSelectedThread().IsActive())

    def test_gpu_thread_continue_selects_active_lane(self):
        """Explicitly continue lane 0 from a divergence point until the nonzero
        branch hits a breakpoint while lane 0 is inactive. The stopped wave
        must fall back to an active lane instead of selecting the explicitly
        resumed but inactive lane 0."""
        self.build()

        source = "hello_world.hip"
        target = lldbutil.run_to_breakpoint_make_target(self)
        launch_info = target.GetLaunchInfo()
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        process = target.Launch(launch_info, error)
        self.assertTrue(process, "Could not create a valid process")
        self.assertSuccess(error, "launch process")
        self.assertTrue(self.gpu_target.IsValid(), "GPU target should be created")

        divergent_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// DIVERGENT STEP"
        )
        nonzero_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// NONZERO LANE BRANCH"
        )
        gpu_threads = self.continue_to_gpu_breakpoint(divergent_breakpoint_id)

        lane_zero_thread = next(
            thread
            for thread in gpu_threads
            if thread.GetFrameAtIndex(0).FindVariable("idx").GetValueAsUnsigned() == 0
        )
        self.assertTrue(lane_zero_thread.IsActive())

        listener = self.prepare_for_gpu_step()
        self.runCmd(f"thread continue {lane_zero_thread.GetIndexID()}")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )

        gpu_threads = lldbutil.get_threads_stopped_at_breakpoint_id(
            self.gpu_process, nonzero_breakpoint_id
        )
        self.assertTrue(gpu_threads, "nonzero lanes should hit the breakpoint")
        self.assertTrue(self.gpu_process.GetSelectedThread().IsActive())

    def test_gpu_breakpoint_delete(self):
        """Test that deleting a GPU breakpoint removes the trap opcode."""
        self.build()

        target = self.createTestTarget()
        process = target.LaunchSimple(None, None, self.get_process_working_directory())
        self.assertTrue(process.IsValid(), "Process is valid")
        self.assertTrue(self.gpu_target.IsValid(), "GPU target should be created")

        source = "hello_world.hip"
        gpu_bkpt_id = self.set_gpu_source_breakpoint(source, "// GPU BREAKPOINT")
        self.assertTrue(
            self.gpu_target.BreakpointDelete(gpu_bkpt_id),
            "GPU breakpoint should be deleted",
        )

        self.setAsync(True)
        listener = self.dbg.GetListener()

        self.select_gpu()
        self.runCmd("c")
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning]
        )

        self.select_cpu()
        self.runCmd("c")
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateRunning]
        )

        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateExited]
        )
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateExited]
        )

    def test_gpu_async_interrupt_and_resume(self):
        """Test interrupting a running GPU process and resuming it."""
        self.build()

        source = "hello_world.hip"
        target = lldbutil.run_to_breakpoint_make_target(self)
        cpu_breakpoint = target.BreakpointCreateBySourceRegex(
            "// CPU BREAKPOINT - INTERRUPT GPU", lldb.SBFileSpec(source)
        )
        self.assertEqual(1, cpu_breakpoint.GetNumLocations())

        launch_info = target.GetLaunchInfo()
        launch_info.SetWorkingDirectory(self.get_process_working_directory())
        error = lldb.SBError()
        process = target.Launch(launch_info, error)
        self.assertTrue(process, "Could not create a valid process")
        self.assertSuccess(error, "launch process")
        self.assertTrue(self.gpu_target.IsValid(), "GPU target should be created")

        sentinel_breakpoint_id = self.set_gpu_source_breakpoint(
            source, "// GPU INTERRUPT SENTINEL"
        )

        self.setAsync(True)
        listener = self.dbg.GetListener()

        self.select_gpu()
        error = self.gpu_process.Continue()
        self.assertSuccess(error, "continue GPU process")
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning]
        )

        self.select_cpu()
        error = self.cpu_process.Continue()
        self.assertSuccess(error, "continue CPU process")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.cpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        self.assertState(self.gpu_process.GetState(), lldb.eStateRunning)

        error = self.gpu_process.Stop()
        self.assertSuccess(error, "interrupt GPU process")
        lldbutil.expect_state_changes(
            self,
            listener,
            self.gpu_process,
            [lldb.eStateStopped],
            timeout=5,
        )
        self.assertStopReason(
            self.gpu_process.GetSelectedThread().GetStopReason(),
            lldb.eStopReasonSignal,
        )

        self.select_gpu()
        error = self.gpu_process.Continue()
        self.assertSuccess(error, "resume interrupted GPU process")
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning]
        )

        self.select_cpu()
        error = self.cpu_process.Continue()
        self.assertSuccess(error, "release interrupt kernel")
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateRunning]
        )

        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateStopped]
        )
        self.assertTrue(
            lldbutil.get_threads_stopped_at_breakpoint_id(
                self.gpu_process, sentinel_breakpoint_id
            ),
            "GPU should hit the sentinel breakpoint after resuming",
        )

    def test_num_threads(self):
        """Test that we get one thread per wave and a lane per work item."""
        self.build()

        # GPU breakpoint should get hit by at least one thread.
        source = "hello_world.hip"
        gpu_threads_at_bp = self.run_to_gpu_breakpoint(source, "// GPU BREAKPOINT")
        self.assertNotEqual(
            None, gpu_threads_at_bp, "GPU should be stopped at breakpoint"
        )

        # We launch one work item for each character in the output string, all
        # in one wave.
        gpu_threads = self.gpu_process.threads
        num_expected_lanes = len("Hello, world!")
        self.assertEqual(len(gpu_threads), 1)
        self.assertEqual(gpu_threads[0].GetNumLanes(), num_expected_lanes)
        self.assertEqual(
            gpu_threads[0].GetActiveLaneMask(), (1 << num_expected_lanes) - 1
        )

        # The shadow thread should not be listed once we have real threads
        for thread in gpu_threads:
            self.assertNotEqual(SHADOW_THREAD_NAME, thread.GetName())

        # The wave is stopped at the breakpoint.
        self.assertEqual(len(gpu_threads_at_bp), 1)

    def test_num_threads_divergent_breakpoint(self):
        """Test the lanes of a wave stopped at a divergent breakpoint."""
        self.build()

        # GPU breakpoint should get hit by at least one thread.
        source = "hello_world.hip"
        gpu_threads_at_bp = self.run_to_gpu_breakpoint(
            source, "// DIVERGENT BREAKPOINT"
        )
        self.assertNotEqual(
            None, gpu_threads_at_bp, "GPU should be stopped at breakpoint"
        )

        # We launch one work item for each character in the output string, all
        # in one wave.
        gpu_threads = self.gpu_process.threads
        total_num_lanes = len("Hello, world!")
        self.assertEqual(len(gpu_threads), 1)
        self.assertEqual(len(gpu_threads_at_bp), 1)
        wave = gpu_threads_at_bp[0]
        self.assertEqual(wave.GetNumLanes(), total_num_lanes)

        # Only the work item of case 7 executes the breakpoint's line, so the
        # wave stops with only lane 7 active and lane 7 selected.
        self.assertEqual(wave.GetActiveLaneMask(), 1 << 7)
        self.assertEqual(wave.GetSelectedLane(), 7)
        self.assertIn("with lanes [7]", wave.GetStopDescription(256))

    def test_lane_commands(self):
        """Test `thread lane list` and `thread lane select` on a wave stopped
        at a divergent breakpoint."""
        self.build()

        source = "hello_world.hip"
        gpu_threads = self.run_to_gpu_breakpoint(source, "// DIVERGENT BREAKPOINT")
        self.assertEqual(1, len(gpu_threads))
        self.select_gpu()
        self.gpu_process.SetSelectedThread(gpu_threads[0])

        self.expect(
            "thread lane list",
            substrs=[
                "13 lanes, active [7]",
                "  lane 0  I",
                "* lane 7  A",
                "  lane 12 I",
            ],
        )

        # An inactive lane can be selected, with a warning, and its variables
        # are read in that lane.
        result = lldb.SBCommandReturnObject()
        self.dbg.GetCommandInterpreter().HandleCommand("thread lane select 3", result)
        self.assertTrue(result.Succeeded(), result.GetError())
        self.assertIn("lane 3 selected", result.GetOutput())
        self.assertIn("lane 3 is inactive", result.GetError())
        self.assertEqual(3, gpu_threads[0].GetSelectedLane())
        self.expect("frame variable idx", substrs=["idx = 3"])

        self.expect(
            "thread lane select 13", error=True, substrs=["has no lane 13 (it has 13)"]
        )
        self.expect("thread lane select x", error=True, substrs=["invalid lane index"])

    def test_no_unexpected_stop(self):
        """Test that when no user breakpoints are set, the process stops at the
        GPU internal breakpoint for GPU target creation, and exits normally
        when continued."""
        self.build()

        target = self.createTestTarget()
        process = target.LaunchSimple(None, None, self.get_process_working_directory())
        self.assertTrue(process.IsValid(), "Process is valid")

        # The GPU target should be created after launch.
        self.assertTrue(self.gpu_target.IsValid(), "GPU target should exist")

        self.setAsync(True)
        listener = self.dbg.GetListener()

        # Continue GPU (non-blocking in async mode)
        self.select_gpu()
        self.runCmd("c")
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning]
        )

        # Continue CPU (non-blocking in async mode)
        self.select_cpu()
        self.runCmd("c")
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateRunning]
        )

        # Now wait for both to exit
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateExited]
        )
        lldbutil.expect_state_changes(
            self, listener, self.cpu_process, [lldb.eStateExited]
        )

    def test_image_list(self):
        """Test that we can load modules on the gpu target."""
        self.build()

        # GPU breakpoint should get hit by at least one thread.
        source = "hello_world.hip"
        gpu_threads = self.run_to_gpu_breakpoint(source, "// GPU BREAKPOINT")
        self.assertNotEqual(None, gpu_threads, "GPU should be stopped at breakpoint")

        # There should two modules loaded for the gpu.
        # There should be one module loaded from the executable (the kernel) and one
        # loaded from memory (driver/debugger lib code).
        # File-backed modules keep their original file path (e.g. /path/to/a.out).
        # Memory-backed modules are named: amd_memory_kernel[start, end)
        gpu_modules = self.gpu_target.modules
        self.assertEqual(2, len(gpu_modules), "GPU should have two modules")

        # Check that one module contains "a.out" (file-backed, keeps original path)
        # and one starts with "amd_memory_kernel[" (memory-backed).
        module_names = [str(module.file) for module in gpu_modules]
        has_file_module = any("a.out" in name for name in module_names)
        has_memory_module = any("amd_memory_kernel[" in name for name in module_names)
        self.assertTrue(
            has_file_module,
            f"Expected a file-backed module with 'a.out' in path, got: {module_names}",
        )
        self.assertTrue(
            has_memory_module,
            f"Expected a memory-backed module with 'amd_memory_kernel[' prefix, got: {module_names}",
        )

        # Verify the "image list" command output shows the [offset-end) bracket
        # for the file-backed embedded GPU module (no space before the bracket).
        # Select GPU target so the command runs against it.
        self.dbg.SetSelectedTarget(self.gpu_target)
        interp = self.dbg.GetCommandInterpreter()
        result = lldb.SBCommandReturnObject()
        interp.HandleCommand("image list", result)
        output = result.GetOutput()
        self.assertTrue(result.Succeeded(), f"image list failed: {result.GetError()}")
        # File-backed module should show path[0x...-0x...) with no space before bracket.
        import re

        has_bracket_format = re.search(r"a\.out\[0x[0-9a-f]+-0x[0-9a-f]+\)", output)
        self.assertTrue(
            has_bracket_format,
            f"Expected 'a.out[offset-end)' format in image list output, got:\n{output}",
        )
        # Memory-backed module should show amd_memory_kernel[start, end)
        self.assertIn(
            "amd_memory_kernel[",
            output,
            f"Expected 'amd_memory_kernel[' in image list output, got:\n{output}",
        )

    def test_wave_and_group_ids(self):
        """Test that a kernel smaller than a wave maps onto a single SIMD group."""
        self.build()

        source = "hello_world.hip"
        self.run_to_gpu_breakpoint(source, "// GPU BREAKPOINT")

        # A single block smaller than a wave lands entirely in one wave, so
        # every thread shares one SIMD id. Lane ids happen to be unique across
        # the process here only because of that; TestMultiWaveAmdGpuPlugin
        # covers a kernel spread over several waves, where they are not.
        gpu_threads = self.gpu_process.threads
        simd_ids = {thread.GetSIMD() for thread in gpu_threads}
        self.assertEqual(
            len(simd_ids), 1, f"all lanes should share one wave, got {simd_ids}"
        )
        self.assertNotIn(
            lldb.LLDB_INVALID_SIMD_ID, simd_ids, "GPU threads should have a SIMD id"
        )

        # A CPU thread is neither a lane nor part of a SIMD group.
        self.stop_cpu_if_running(self.dbg.GetListener())
        cpu_thread = self.cpu_process.GetThreadAtIndex(0)
        self.assertTrue(cpu_thread.IsValid(), "CPU thread should be valid")
        self.assertEqual(cpu_thread.GetLaneID(), lldb.LLDB_INVALID_LANE_ID)
        self.assertEqual(cpu_thread.GetSIMD(), lldb.LLDB_INVALID_SIMD_ID)
