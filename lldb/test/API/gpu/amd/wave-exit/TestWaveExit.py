"""Step past the last instruction of a wave at a breakpoint."""

import lldb
from amdgpu_testcase import AmdGpuTestCaseBase
from lldbsuite.test import lldbutil


class TestWaveExit(AmdGpuTestCaseBase):
    def stop_at_kernel_end(self):
        self.build()
        threads = self.run_to_gpu_breakpoint("wave_exit.hip", "// KERNEL END")
        self.prepare_for_gpu_step()
        waves = {t.GetSIMD(): t for t in threads}
        self.assertEqual(len(waves), 2)
        for thread in waves.values():
            pc = thread.GetFrameAtIndex(0).GetPCAddress()
            inst = self.gpu_target.ReadInstructions(pc, 1)[0]
            self.assertEqual(inst.GetMnemonic(self.gpu_target), "s_endpgm")
        return waves.values()

    def expect_wave_exit(self):
        lldbutil.expect_state_changes(
            self,
            self.dbg.GetListener(),
            self.gpu_process,
            [lldb.eStateRunning, lldb.eStateStopped],
        )
        self.assertEqual(
            self.gpu_process.GetSelectedThread().GetStopDescription(256),
            "stepped wave exited",
        )

    def test_step_one_wave(self):
        """A suspended wave keeps its breakpoint while the other wave exits."""
        stepping, held = self.stop_at_kernel_end()
        tid = stepping.GetThreadID()
        held_tid = held.GetThreadID()
        pc = held.GetFrameAtIndex(0).GetPC()
        bp_id = held.GetStopReasonDataAtIndex(0)

        process = self.gpu_process
        self.assertTrue(process.SetSelectedThread(stepping))
        error = lldb.SBError()
        stepping.StepInstruction(False, error)
        self.assertSuccess(error)
        self.expect_wave_exit()
        self.assertFalse(process.GetThreadByID(tid).IsValid())
        held = process.GetThreadByID(held_tid)
        self.assertTrue(held.IsValid())
        self.assertStopReason(held.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertEqual(held.GetStopReasonDataAtIndex(0), bp_id)
        self.assertEqual(held.GetFrameAtIndex(0).GetPC(), pc)

        # The held wave can still be stepped after the first wave exits.
        self.assertTrue(process.SetSelectedThread(held))
        held.StepInstruction(False, error)
        self.assertSuccess(error)
        self.expect_wave_exit()
        self.assertFalse(process.GetThreadByID(held_tid).IsValid())

    def test_step_both_waves(self):
        """Both waves can exit while stepping over a shared breakpoint."""
        threads = self.stop_at_kernel_end()
        tids = [t.GetThreadID() for t in threads]
        self.runCmd("thread step-inst -m all-threads")
        self.expect_wave_exit()
        for tid in tids:
            self.assertFalse(self.gpu_process.GetThreadByID(tid).IsValid())
