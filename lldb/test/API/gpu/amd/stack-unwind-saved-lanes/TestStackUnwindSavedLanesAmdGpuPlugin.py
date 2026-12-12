"""
Unwinding through a VGPR whose active lanes a callee saved elsewhere (AMDGPU
plugin, live).

saved_lanes.hip stops in leaf(), called by clobber() from rec(0) .. rec(3).
Each rec() frame keeps its return address and its caller's frame pointer in
lanes of v40, and clobber() overwrites v40. clobber()'s call frame information
puts the caller's v40 back together with DW_OP_LLVM_call_frame_entry_reg and
DW_OP_LLVM_select_bit_piece: the lanes active on entry come from where
clobber() saved them, the others from v40. clobber() saves them in an AGPR, or
in private memory when built with -amdgpu-spill-vgpr-to-agpr=0.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from amdgpu_testcase import *

SOURCE = "saved_lanes.hip"
REC_FRAMES = 4  # rec(0) .. rec(3)
SAVE_TO_MEMORY = "-mllvm -amdgpu-spill-vgpr-to-agpr=0"


class StackUnwindSavedLanesAmdGpuTestCase(AmdGpuTestCaseBase):
    def run_to_leaf(self, cflags_extras: str = "") -> lldb.SBThread:
        """Build, launch, and stop in leaf()."""
        self.build(dictionary={"CFLAGS_EXTRAS": cflags_extras})
        gpu_threads = self.run_to_gpu_breakpoint(SOURCE, "// GPU BREAKPOINT")
        self.assertTrue(gpu_threads, "GPU should be stopped at the breakpoint")
        self.select_gpu()
        return gpu_threads[0]

    def read_lanes(self, frame: lldb.SBFrame, reg_name: str) -> list:
        """Return the 32-bit lanes of a vector register in a frame."""
        reg = frame.FindRegister(reg_name)
        self.assertTrue(reg.IsValid(), f"{reg_name} should be available")
        data = reg.GetData()
        error = lldb.SBError()
        lanes = [
            data.GetUnsignedInt32(error, offset)
            for offset in range(0, data.GetByteSize(), 4)
        ]
        self.assertSuccess(error, f"read the lanes of {reg_name}")
        return lanes

    def check_backtrace(self, thread: lldb.SBThread):
        """The backtrace has leaf(), clobber(), every rec() frame, then the
        kernel."""
        self.assertEqual(thread.GetNumFrames(), REC_FRAMES + 3)
        self.assertIn("leaf", thread.GetFrameAtIndex(0).GetFunctionName())
        self.assertIn("clobber", thread.GetFrameAtIndex(1).GetFunctionName())
        for n in range(REC_FRAMES):
            frame = thread.GetFrameAtIndex(n + 2)
            self.assertIn("rec", frame.GetFunctionName())
            self.assertEqual(frame.FindVariable("n").GetValueAsSigned(), n)
        self.assertIn(
            "saved_lanes_kernel",
            thread.GetFrameAtIndex(REC_FRAMES + 2).GetFunctionName(),
        )

    def check_caller_v40(self, thread: lldb.SBThread):
        """rec(0)'s v40 has the lane that was active in clobber() from where
        clobber() saved it, and the other lanes from v40."""
        # Only lane 0 runs, and clobber() wrote it.
        clobber_v40 = self.read_lanes(thread.GetFrameAtIndex(1), "v40")
        self.assertEqual(clobber_v40[0], 0xFFFFFFFF)

        rec0 = thread.GetFrameAtIndex(2)
        rec1 = thread.GetFrameAtIndex(3)
        v40 = self.read_lanes(rec0, "v40")
        self.assertNotEqual(v40[0], 0xFFFFFFFF)
        self.assertEqual(v40[1:], clobber_v40[1:])
        # rec()'s call frame information keeps its return address in lanes 0
        # and 1 of v40 and its caller's frame pointer, s33, in lane 6:
        #   PC_REG DW_OP_regx VGPR40, DW_OP_bit_piece 0x20 0x0,
        #          DW_OP_regx VGPR40, DW_OP_bit_piece 0x20 0x20
        #   SGPR33 DW_OP_regx VGPR40, DW_OP_LLVM_user DW_OP_LLVM_offset_uconst 0x18
        self.assertEqual(v40[0] | (v40[1] << 32), rec1.GetPC())
        self.assertEqual(v40[6], rec1.FindRegister("s33").GetValueAsUnsigned())

    def test_backtrace(self):
        """The backtrace goes through the frame that saved v40's active lanes
        in an AGPR."""
        thread = self.run_to_leaf()
        self.check_backtrace(thread)
        self.check_caller_v40(thread)

    def test_backtrace_saved_in_memory(self):
        """The backtrace goes through the frame that saved v40's active lanes
        in private memory."""
        thread = self.run_to_leaf(SAVE_TO_MEMORY)
        self.check_backtrace(thread)
        self.check_caller_v40(thread)

    def test_step_out(self):
        """Stepping out of rec(0) returns to rec(1)."""
        thread = self.run_to_leaf()
        listener = self.prepare_for_gpu_step()
        self.assertTrue(self.gpu_process.SetSelectedThread(thread))

        error = lldb.SBError()
        thread.StepOutOfFrame(thread.GetFrameAtIndex(2), error)
        self.assertSuccess(error, "step out of rec(0)")
        lldbutil.expect_state_changes(
            self, listener, self.gpu_process, [lldb.eStateRunning, lldb.eStateStopped]
        )

        thread = self.gpu_process.GetSelectedThread()
        self.assertEqual(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        self.assertEqual(
            thread.GetFrameAtIndex(0).FindVariable("n").GetValueAsSigned(), 1
        )
