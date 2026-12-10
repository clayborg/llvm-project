"""
Test instruction steps of a GPU thread: `stepi` and `nexti` step the thread's
warp until the selected lane can run, and leave unrelated warps where they are.
At a call, `nexti` continues the GPU to the return and runs every warp.
"""

import re

import lldb
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_decorators import WARP_STEPPING, skipUnlessNVGPU

from stepping import SOURCE, SteppingTestCase

# The size of a GPU instruction.
INSTRUCTION_SIZE = 16
# More instructions than a line of the program has.
MAX_STEPS = 32
# More instructions than a kernel of the program runs.
MAX_KERNEL_STEPS = 256


class TestNVGPUStepping(SteppingTestCase):
    def step_to_barrier(self, thread: lldb.SBThread, marker: str) -> None:
        """Step `thread` by instruction to the barrier that ends the line
        before the one marked `marker`."""
        after = self.gpu_breakpoint(SOURCE, marker)
        self.assertEqual(after.GetNumLocations(), 1)
        barrier = after.GetLocationAtIndex(0).GetLoadAddress() - INSTRUCTION_SIZE
        self.gpu_target.BreakpointDelete(after.GetID())
        for _ in range(MAX_KERNEL_STEPS):
            if thread.frame[0].GetPC() == barrier:
                return
            self.step_gpu_instruction(thread)
        self.fail(f"{MAX_KERNEL_STEPS} instruction steps did not reach the barrier")

    def run_to_warp_instruction(self, kernel, opcode):
        marker = (
            "__global__ void WarpSync"
            if kernel == "warp"
            else "__global__ void Counted"
        )
        thread = self.run_to_kernel_line(kernel, marker)
        instructions = thread.frame[0].GetFunction().GetInstructions(self.gpu_target)
        for inst in instructions:
            mnemonic = inst.GetMnemonic(self.gpu_target)
            if opcode == "BRA" and not mnemonic.startswith("@"):
                continue
            if mnemonic.split()[-1].split(".")[0] == opcode:
                pc = inst.GetAddress().GetLoadAddress(self.gpu_target)
                break
        else:
            self.fail(f"missing {opcode} in {marker}")
        if thread.frame[0].GetPC() != pc:
            bp = self.gpu_target.BreakpointCreateByAddress(pc)
            thread = self.continue_gpu_until_breakpoint(bp)[0]
            self.gpu_target.BreakpointDelete(bp.GetID())
        return thread, inst

    def check_divergent_barrier(self, opcode, step_over):
        kernel = "warp" if opcode == "WARPSYNC" else "count"
        thread, inst = self.run_to_warp_instruction(kernel, opcode)
        warp = self.warp_threads(thread)
        waiting = [t for t in warp if not t.IsActive()]
        self.assertEqual(len(waiting), 16)
        self.assertTrue(thread.IsActive())
        frame = thread.frame[0]
        pc = frame.GetPC()
        output = self.read_int_variable(frame, "output")
        self.assertEqual(self.read_gpu_memory(output, "global", 4), bytes(4))
        destinations = {pc + inst.GetByteSize()}
        if "COLLECTIVE" in inst.GetMnemonic(self.gpu_target):
            # A lane promoted by a collective at another PC can resume at
            # the end of its own collective block.
            operands = inst.GetOperands(self.gpu_target)
            destinations.add(int(operands.rsplit(",", 1)[-1], 0))
        self.step_gpu_instruction(thread, step_over=step_over)
        self.assertTrue(thread.IsActive())
        self.assertIn(thread.frame[0].GetPC(), destinations)
        # Lane zero was on the other path and wrote 2 before arriving.
        self.assertEqual(
            int.from_bytes(self.read_gpu_memory(output, "global", 4), "little"), 2
        )
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_bsync(self):
        self.check_divergent_barrier("BSYNC", False)

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_nexti_bsync(self):
        self.check_divergent_barrier("BSYNC", True)

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_warpsync(self):
        self.check_divergent_barrier("WARPSYNC", False)

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_nexti_warpsync(self):
        self.check_divergent_barrier("WARPSYNC", True)

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_reactivates_taken_lane(self):
        thread, branch = self.run_to_warp_instruction("count", "BRA")
        lane = next(
            t for t in self.warp_threads(thread) if self.thread_coords(t)[1][0] == 0
        )
        self.assertTrue(lane.IsActive())
        target = int(branch.GetOperands(self.gpu_target), 0)
        self.step_gpu_instruction(lane)
        self.assertTrue(lane.IsActive())
        self.assertEqual(lane.frame[0].GetPC(), target)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_breakpoint_while_reactivating_a_lane(self):
        active = self.run_to_kernel_line("count", "// counted instructions")
        waiting = next(t for t in self.warp_threads(active) if not t.IsActive())
        pc = active.frame[0].GetPC() + INSTRUCTION_SIZE
        bp = self.gpu_target.BreakpointCreateByAddress(pc)
        self.start_gpu_instruction_step(waiting)
        self.wait_for_gpu_to_stop()
        hits = self.assert_gpu_stop_at_breakpoint(bp)
        self.assertEqual({t.frame[0].GetPC() for t in hits}, {pc})
        self.assertFalse(waiting.IsActive())
        self.gpu_target.BreakpointDelete(bp.GetID())

        # The lane is already parked when the next step starts. LLDB must
        # still execute the instruction at its saved PC once it is active.
        saved_pc = waiting.frame[0].GetPC()
        self.step_gpu_instruction(waiting)
        self.assertTrue(waiting.IsActive())
        self.assertEqual(waiting.frame[0].GetPC(), saved_pc + INSTRUCTION_SIZE)
        self.continue_gpu_to_exit()

    def pcs(self, threads):
        return {t.GetThreadID(): t.frame[0].GetPC() for t in threads}

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_runs_one_instruction(self):
        """`stepi` moves a thread to the next instruction, along with the
        threads of its warp that run with it. The threads of the warp that
        wait on the other path of a branch stay where they are."""
        thread = self.run_to_kernel_line("count", "// counted instructions")
        warp = self.warp_threads(thread)
        running = [t for t in warp if t.IsActive()]
        waiting = [t for t in warp if not t.IsActive()]
        self.assertEqual((len(running), len(waiting)), (16, 16))
        waiting_pcs = self.pcs(waiting)
        pc = thread.frame[0].GetPC()
        for step in range(1, 4):
            self.step_gpu_instruction(thread)
            self.assertEqual(
                set(self.pcs(running).values()), {pc + step * INSTRUCTION_SIZE}
            )
            self.assertEqual(self.pcs(waiting), waiting_pcs)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_refreshes_every_lane_in_a_divergent_warp(self):
        """A step refreshes the cached registers of active and parked lanes."""
        _, branch = self.run_to_warp_instruction("count", "BRA")
        taken_pc = int(branch.GetOperands(self.gpu_target), 0)
        bp = self.gpu_breakpoint(SOURCE, "// counted instructions")
        thread = self.continue_gpu_until_breakpoint(bp)[0]
        self.gpu_target.BreakpointDelete(bp.GetID())
        warp = self.warp_threads(thread)
        active = {lane.GetThreadID() for lane in warp if lane.IsActive()}
        self.assertEqual((len(warp), len(active)), (32, 16))

        # Each lane has its own LLDB register context, even for a warp-wide
        # register. Change UR4 behind LLDB so a stale read is observable in
        # the parked lanes too. The counted instructions only add integers.
        pc = thread.frame[0].GetPC()
        original = self.read_register(thread.frame[0], "UR4")
        for lane in warp:
            expected_pc = pc if lane.GetThreadID() in active else taken_pc
            self.assertEqual(self.read_register(lane.frame[0], "PC"), expected_pc)
            self.assertEqual(self.read_register(lane.frame[0], "UR4"), original)
        changed = original ^ 0xFFFFFFFF
        self.write_register_behind_lldb(thread, "UR4", changed)
        # The second selected lane ran implicitly in the first step. Each stop
        # must list only the siblings of the lane selected for that step.
        sibling = next(lane for lane in warp if lane != thread and lane.IsActive())
        for step, selected in enumerate((thread, sibling), start=1):
            self.step_gpu_instruction(selected)
            for lane in warp:
                tid = lane.GetThreadID()
                expected_pc = (
                    pc + step * INSTRUCTION_SIZE if tid in active else taken_pc
                )
                self.assertEqual(
                    self.read_register(lane.frame[0], "PC"), expected_pc, tid
                )
                self.assertEqual(self.read_register(lane.frame[0], "UR4"), changed, tid)

            reply = self.send_gpu_packet(f"qThreadStopInfo{selected.GetThreadID():x}")
            resumed = reply.partition("implicitly_resumed_threads:")[2].split(";")[0]
            self.assertCountEqual(
                resumed.split(","),
                [f"{lane.GetThreadID():x}" for lane in warp if lane != selected],
                f"implicitly resumed threads after step {step}",
            )
        self.write_register(thread, "UR4", original)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_onto_a_breakpoint(self):
        """A `stepi` that takes a thread to an instruction with a breakpoint
        stops for the breakpoint, which each thread that the step ran hits
        once. The next step leaves the breakpoint without another hit."""
        thread = self.run_to_kernel_line("count", "// counted instructions")
        running = [t for t in self.warp_threads(thread) if t.IsActive()]
        address = thread.frame[0].GetPC() + INSTRUCTION_SIZE
        breakpoint = self.gpu_target.BreakpointCreateByAddress(address)
        self.assertEqual(breakpoint.GetNumLocations(), 1)

        self.step_gpu_instruction(thread, stop_reason=lldb.eStopReasonBreakpoint)
        self.assertEqual(set(self.pcs(running).values()), {address})
        self.assertEqual(breakpoint.GetHitCount(), len(running))

        self.step_gpu_instruction(thread)
        self.assertEqual(thread.frame[0].GetPC(), address + INSTRUCTION_SIZE)
        self.assertEqual(breakpoint.GetHitCount(), len(running))
        self.continue_gpu_to_exit(keep_breakpoints=True)
        self.assertEqual(breakpoint.GetHitCount(), len(running))

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_enters_a_device_call(self):
        """`stepi` follows a call into the function it calls, and the kernel's
        other warp does not move meanwhile."""
        thread = self.run_to_kernel_line("call", "// device call")
        warp = {t.GetThreadID() for t in self.warp_threads(thread)}
        others = [t for t in self.gpu_process.threads if t.GetThreadID() not in warp]
        self.assertEqual(len(others), 32)
        other_pcs = self.pcs(others)
        for _ in range(MAX_STEPS):
            self.step_gpu_instruction(thread)
            if "Called" in thread.frame[0].GetFunctionName():
                break
        else:
            self.fail(f"{MAX_STEPS} instruction steps did not enter Called")
        self.assertIn("Calls", thread.frame[1].GetFunctionName())
        self.assertEqual(self.pcs(others), other_pcs)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_nexti_steps_over_a_device_call(self):
        """`nexti` runs a call to its return, and stops in the caller."""
        thread = self.run_to_kernel_line("call", "// device call")
        after_call = line_number(SOURCE, "// after device call")
        for _ in range(MAX_STEPS):
            self.step_gpu_instruction(thread, step_over=True)
            frame = thread.frame[0]
            self.assertIn("Calls", frame.GetFunctionName())
            if frame.GetLineEntry().GetLine() == after_call:
                break
        else:
            self.fail(f"{MAX_STEPS} instruction steps did not pass the call")
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_of_the_last_instruction_of_a_kernel(self):
        """A `stepi` of the last instruction of a kernel's last warp leaves no
        thread to report that the step completed. The GPU stops with SIGSTOP
        instead, and the program runs on from there."""
        thread = self.run_to_kernel_line("count", "// counted instructions")
        before_exit = self.break_before_host_exit()
        for _ in range(MAX_KERNEL_STEPS):
            self.start_gpu_instruction_step(thread)
            self.wait_for_gpu_to_stop()
            if thread.GetStopReason() != lldb.eStopReasonPlanComplete:
                break
        else:
            self.fail(f"{MAX_KERNEL_STEPS} instruction steps did not end the kernel")
        self.assertEqual(
            self.gpu_process.GetNumThreads(), 1, self._describe_gpu_threads()
        )
        self.assert_stopped_by_signal(self.gpu_process.GetSelectedThread(), "SIGSTOP")
        self.continue_past_kernel_exit(before_exit)

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_interrupt_ends_a_step_that_waits_at_a_barrier(self):
        """A `stepi` of a block's barrier does not complete until the block's
        other warp reaches the barrier. An interrupt ends the step: the GPU
        stops with SIGSTOP, as for any interrupt, and runs on from there."""
        thread = self.run_to_kernel_line("held", "// before barrier")
        release = self.read_int_variable(thread.frame[0], "release")
        self.step_to_barrier(thread, "// after barrier")
        self.start_gpu_instruction_step(thread)
        self.assertTrue(
            self.wait_until(
                lambda: self.pull_state(self.gpu_process) == lldb.eStateRunning
            ),
            "the step should wait at the barrier",
        )

        self.assertSuccess(self.gpu_process.Stop(), "interrupt the step")
        self.wait_for_gpu_to_stop()
        self.assert_stopped_by_signal(self.gpu_process.GetSelectedThread(), "SIGSTOP")
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonSignal)
        self.assertEqual(self.gpu_process.GetNumThreads(), 64)

        # Let the other warp reach the barrier, so that both pass it.
        self.memory_roundtrip(release, "global", 0, 1, thread)
        after = self.gpu_breakpoint(SOURCE, "// after barrier")
        self.continue_gpu_until_breakpoint(after)
        self.assertEqual(len(self.for_each_thread_at_breakpoint(after, 64)), 64)
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_step_runs_another_warp_to_a_breakpoint_after_a_trap(self):
        """A step of a warp that waits at a barrier runs the block's other
        warp. When that warp runs into a trap that the program contains, right
        before a breakpoint, the step stops for the breakpoint, which each
        thread of the other warp hits once."""
        thread = self.run_to_kernel_line("trap", "// before trapped barrier")
        warp = {t.GetThreadID() for t in self.warp_threads(thread)}
        breakpoint = self.gpu_breakpoint(SOURCE, "// after second trap")
        self.assertEqual(breakpoint.GetNumLocations(), 1)
        release = self.read_int_variable(thread.frame[0], "release")
        self.memory_roundtrip(release, "global", 0, 1, thread)
        self.step_to_barrier(thread, "// after trapped barrier")

        # The step of the barrier runs the other warp into the first trap.
        self.step_gpu_instruction(thread)
        others = [t for t in self.gpu_process.threads if t.GetThreadID() not in warp]
        self.assertEqual(len(others), 32)
        for other in others:
            self.assert_stopped_by_signal(other, "SIGTRAP")
        self.assertEqual(breakpoint.GetHitCount(), 0)

        # The warp waits at the barrier, so its next step runs the other warp
        # again, into the second trap.
        self.start_gpu_instruction_step(thread)
        self.wait_for_gpu_to_stop()
        stopped = self.assert_gpu_stop_at_breakpoint(breakpoint)
        self.assertEqual(
            {t.GetThreadID() for t in stopped}, {t.GetThreadID() for t in others}
        )
        self.assertEqual(breakpoint.GetHitCount(), 32)

        # The breakpoint interrupted the step, which the next resume completes.
        self.continue_gpu_until_stop_reason(
            lldb.eStopReasonPlanComplete, max_continues=1
        )
        self.continue_gpu_to_exit(keep_breakpoints=True)
        self.assertEqual(breakpoint.GetHitCount(), 32)

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_keeps_selected_thread(self):
        """`stepi` advances the PC of the selected thread and keeps that thread
        selected at the stop."""
        self.run_to_kernel_line("count", "// counted instructions")
        first_tid = self.gpu_process.GetThreadAtIndex(0).GetThreadID()
        thread = self.select_gpu_thread(threadidx=(7,))
        self.assertNotEqual(thread.GetThreadID(), first_tid)
        self.assertTrue(thread.IsActive())
        pc = thread.frame[0].GetPC()

        self.step_gpu_instruction(thread)
        self.assertEqual(thread.frame[0].GetPC(), pc + INSTRUCTION_SIZE)
        self.assertEqual(
            self.gpu_process.GetSelectedThread().GetThreadID(),
            thread.GetThreadID(),
        )
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_stepi_off_breakpoint_sends_no_breakpoint_packets(self):
        """`stepi` from an enabled breakpoint steps the warp directly through
        the debugger API without sending `z0` or `Z0` packets."""
        breakpoint, thread = self.run_to_kernel_breakpoint(
            "count", "// counted instructions", keep_breakpoint=True
        )
        pc = thread.frame[0].GetPC()
        hits = breakpoint.GetHitCount()

        sent = self.gpu_packets_sent_during(lambda: self.step_gpu_instruction(thread))
        self.assertEqual(thread.frame[0].GetPC(), pc + INSTRUCTION_SIZE)
        self.assertEqual(breakpoint.GetHitCount(), hits)
        step_packet = re.compile(r"\$([sS][0-9a-f]*#|vCont[^#]*;[sS])")
        self.assertTrue(
            any(step_packet.search(line) for line in sent),
            f"a step packet among:\n{sent}",
        )
        mutations = [line for line in sent if re.search(r"\$[zZ]0,", line)]
        self.assertEqual(mutations, [], "breakpoint packets during stepi")
        self.continue_gpu_to_exit()

    @skipUnlessNVGPU(WARP_STEPPING)
    def test_exception_interrupts_stepi(self):
        """An exception raised on a stepped instruction ends `stepi` with the
        faulting thread stopped for the exception."""
        self.run_to_kernel_line("fault", "// before fault")
        thread = self.select_gpu_thread(threadidx=(5,))
        for _ in range(MAX_STEPS):
            self.start_gpu_instruction_step(thread)
            self.wait_for_gpu_to_stop()
            if thread.GetStopReason() != lldb.eStopReasonPlanComplete:
                break
        else:
            self.fail(f"{MAX_STEPS} instruction steps did not fault")
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonException)
        self.assertEqual(
            self.gpu_process.GetSelectedThread().GetThreadID(),
            thread.GetThreadID(),
        )
        self.continue_gpu_to_exit()
