"""
Exhaustively test the nvgpu-core plugin against an artificial GPU core file.

One core (built in-memory by NVGPUCoreBuilder, serialized via yaml2obj) covers
every register across multiple threads with distinct formula-derived values,
every reader-supported memory space, multiple constant banks across grids, and
every stop-reason mechanism -- with no live GPU or CUDA runtime.
"""

import pathlib
import struct

import lldb

from lldbsuite.test.tools.gpu.nvgpu_core_testcase import NVGPUCoreTestCaseBase
from lldbsuite.test.tools.gpu.nvgpu_core_builder import (
    NVGPUCoreBuilder,
    cudbg_exception,
    cudbg_faults,
)


class TestNVGPUArtificialCore(NVGPUCoreTestCaseBase):
    # PC points inside the elfv8.cubin fixture so the primary thread drives
    # both register reads and cubin symbolication (values from
    # ../disass/TestNVGPUDisass.py).
    CUBIN_PATH = "../disass/elfv8.cubin"
    PC = 0x00007FFFCF280300
    SYMBOL_NAME = "acosf"

    # Device-advertised register-class sizes (the bound the reader clamps to).
    NUM_R = 255  # R0..R254; RZ is the separate always-zero R255
    NUM_UR = 255  # UR0..UR254; URZ is the separate always-zero UR255
    NUM_P = 8  # P0..P7; P7 == PT, always 1
    NUM_UP = 8  # UP0..UP7; UP7 == UPT, always 1

    GLOBAL_ADDR = 0x100000000
    GLOBAL_ADDR2 = 0x100001000
    MANAGED_ADDR = 0x200000000
    MANAGED_ADDR2 = 0x200001000
    SHARED_ADDR = 0x300000
    SHARED_ADDR2 = 0x301000
    LOCAL_ADDR = 0x200000
    LOCAL_ADDR2 = 0x201000
    CONST_ADDR = 0x400000  # grid 1, bank 0
    CONST_ADDR2 = 0x401000  # grid 1, bank 1
    CONST_ADDR_G2 = 0x500000  # grid 2, bank 0
    ABSENT_ADDR = 0x100100000  # backed by nothing

    # Grid 1's parameter offset deliberately collides with its shared-memory
    # address. Explicit address-space dispatch must still select param data.
    PARAM_ADDR = SHARED_ADDR
    PARAM_ADDR2 = 0x600000
    PARAM_ADDR3 = 0x700000  # grid 3 intentionally has no parameter payload

    CONTEXT_ID = 0x101
    CONTEXT_ID2 = 0x202
    CONTEXT_ID3 = 0x303
    SHARED_WINDOW_BASE = 0x10000000000
    LOCAL_WINDOW_BASE = 0x10010000000
    SHARED_WINDOW_BASE2 = 0x20000000000
    LOCAL_WINDOW_BASE2 = 0x20010000000
    SHARED_WINDOW_BASE3 = 0x30000000000
    LOCAL_WINDOW_BASE3 = 0x30010000000

    PC_T1 = 0x00007FFFCF281000
    ERROR_PC_T1 = 0x00000000ABCD1000

    # Per-thread value formulas; the builder fills leaves and tests assert with
    # the same formula. P7/UP7 are the always-1 constant predicates (PT/UPT).

    @staticmethod
    def reg_value(t, i):
        return 0x0A000000 | (t << 16) | i

    @staticmethod
    def ureg_value(t, i):
        return 0x0B000000 | (t << 16) | i

    @staticmethod
    def pred_value(t, i):
        if i == 7:
            return 1
        return 1 if (i + t) % 2 == 0 else 0

    @staticmethod
    def upred_value(t, i):
        if i == 7:
            return 1
        return 1 if (i // 2 + t) % 2 == 0 else 0

    @staticmethod
    def _thread_name(block, thread):
        return (
            f"blockIdx(x={block[0]} y={block[1]} z={block[2]}) "
            f"threadIdx(x={thread[0]} y={thread[1]} z={thread[2]})"
        )

    def _fill_register_thread(self, b, lane, warp, t):
        """Fill a lane and its single-lane warp with full register leaves."""
        b.set_lane_registers(lane, [self.reg_value(t, i) for i in range(self.NUM_R)])
        b.set_warp_uniform_registers(
            warp, [self.ureg_value(t, i) for i in range(self.NUM_UR)]
        )
        b.set_lane_predicates(lane, [self.pred_value(t, i) for i in range(self.NUM_P)])
        b.set_warp_uniform_predicates(
            warp, [self.upred_value(t, i) for i in range(self.NUM_UP)]
        )

    def _build_full_core(self):
        """Two register-bearing threads across two grids, a fan of lanes
        covering every exception code, a trap warp, and a no-reason lane, plus
        multiple memory sections and constant banks."""
        cubin = pathlib.Path(self.getSourcePath(self.CUBIN_PATH)).read_bytes()

        b = NVGPUCoreBuilder()
        dev = b.add_device(
            sm_major=8,
            sm_minor=0,
            num_regs_per_lane=self.NUM_R,
            num_predicates_per_lane=self.NUM_P,
            num_uniform_regs_per_warp=self.NUM_UR,
            num_uniform_predicates_per_warp=self.NUM_UP,
        )
        # SM exception 4 drives the "borrow from SM" stop reason for active
        # lanes on a warp whose errorPC is valid.
        sm = b.add_sm(
            dev,
            exception=cudbg_exception("WARP_ILLEGAL_INSTRUCTION"),
            error_pc=self.PC,
        )

        # Primary thread (grid 1): cubin anchor and SM-borrow stop case.
        primary_block = (3, 0, 0)
        primary_thread = (2, 0, 0)
        cta0 = b.add_cta(sm, grid_id=1, block_idx=primary_block)
        warp0 = b.add_warp(
            cta0, valid_lanes_mask=1, active_lanes_mask=1, error_pc=self.PC
        )
        lane0 = b.add_lane(warp0, lane_id=0, thread_idx=primary_thread, pc=self.PC)
        self._fill_register_thread(b, lane0, warp0, t=0)
        b.add_shared_memory(
            cta0, self.SHARED_ADDR, struct.pack("<II", 0xABCD0000, 0xABCD0001)
        )
        b.add_local_memory(lane0, self.LOCAL_ADDR, struct.pack("<I", 0xFEEDFACE))

        # Second register-bearing thread in grid 2 (for per-grid const-bank
        # isolation), with its own warp carrying distinct uniforms and errorPC.
        t1_block = (1, 0, 0)
        t1_thread = (5, 1, 0)
        cta1 = b.add_cta(sm, grid_id=2, block_idx=t1_block)
        warp1 = b.add_warp(
            cta1, valid_lanes_mask=1, active_lanes_mask=1, error_pc=self.ERROR_PC_T1
        )
        lane1 = b.add_lane(warp1, lane_id=0, thread_idx=t1_thread, pc=self.PC_T1)
        self._fill_register_thread(b, lane1, warp1, t=1)
        b.add_shared_memory(
            cta1, self.SHARED_ADDR2, struct.pack("<II", 0xBEEF0000, 0xBEEF0001)
        )
        b.add_local_memory(lane1, self.LOCAL_ADDR2, struct.pack("<I", 0xFEED1111))

        self.reg_threads = [
            {
                "name": self._thread_name(primary_block, primary_thread),
                "t": 0,
                "pc": self.PC,
                "error_pc": self.PC,
            },
            {
                "name": self._thread_name(t1_block, t1_thread),
                "t": 1,
                "pc": self.PC_T1,
                "error_pc": self.ERROR_PC_T1,
            },
        ]

        # One warp whose lanes each carry a definitive per-lane exception code,
        # plus one quiet lane. The primary thread's stop comes from SM-borrow,
        # and its description carries its warp's error PC.
        warp_illegal = cudbg_exception("WARP_ILLEGAL_INSTRUCTION")
        self.stop_threads = []
        self.stop_threads.append(
            {
                "name": self.reg_threads[0]["name"],
                "reason": lldb.eStopReasonException,
                "substr": f"CUDA Exception({warp_illegal}): "
                f"Warp Illegal Instruction at {self.PC:#x}",
            }
        )
        # The second register thread borrows the same SM exception, but its
        # warp records an error PC of its own, which it reports instead of the
        # SM's.
        self.stop_threads.append(
            {
                "name": self.reg_threads[1]["name"],
                "reason": lldb.eStopReasonException,
                "substr": f"CUDA Exception({warp_illegal}): "
                f"Warp Illegal Instruction at {self.ERROR_PC_T1:#x}",
            }
        )

        # One lane per fault the SDK defines. The description LLDB prints is
        # only checked up to its code: the exact wording comes from
        # CUDAExceptionToString, whose newer cases are gated on the CUDBG API
        # revision the build compiled against, so a code's spelled-out name is
        # not predictable from here. The primary thread above pins one down
        # verbatim, which is enough to catch the prefix losing its suffix.
        faults = cudbg_faults()
        none_lane_id = len(faults)
        valid_mask = (1 << (len(faults) + 1)) - 1
        warp_exc = b.add_warp(
            cta1, valid_lanes_mask=valid_mask, active_lanes_mask=valid_mask
        )
        for lane_id, name in enumerate(faults):
            thread_idx = (lane_id, 3, 0)
            lane = b.add_lane(
                warp_exc,
                lane_id=lane_id,
                thread_idx=thread_idx,
                exception=cudbg_exception(name),
            )
            # A lane only materializes a thread if it has a per-lane leaf.
            b.set_lane_registers(lane, [0])
            self.stop_threads.append(
                {
                    "name": self._thread_name(t1_block, thread_idx),
                    "reason": lldb.eStopReasonException,
                    "substr": f"CUDA Exception({cudbg_exception(name)}): ",
                }
            )
        # No exception, no errorPC, unbroken warp -> no stop reason.
        none_thread = (0, 5, 0)
        none_lane = b.add_lane(
            warp_exc, lane_id=none_lane_id, thread_idx=none_thread
        )
        b.set_lane_registers(none_lane, [0])
        self.stop_threads.append(
            {
                "name": self._thread_name(t1_block, none_thread),
                "reason": lldb.eStopReasonNone,
                "substr": None,
            }
        )

        # An inline trap is reported as SIGTRAP.
        trap_block = (2, 0, 0)
        trap_thread = (0, 2, 0)
        cta2 = b.add_cta(sm, grid_id=3, block_idx=trap_block)
        warp_trap = b.add_warp(
            cta2, valid_lanes_mask=1, active_lanes_mask=1, is_warp_broken=True
        )
        trap_lane = b.add_lane(warp_trap, lane_id=0, thread_idx=trap_thread)
        b.set_lane_registers(trap_lane, [0])
        self.trap_thread_name = self._thread_name(trap_block, trap_thread)
        self.stop_threads.append(
            {
                "name": self.trap_thread_name,
                "reason": lldb.eStopReasonSignal,
                "substr": "signal SIGTRAP",
            }
        )
        self.grid2_no_local_thread_name = self._thread_name(t1_block, (0, 3, 0))

        self.expected_num_threads = len(self.reg_threads) + len(faults) + 2

        # Each grid resolves through its context row. Grids 1 and 2 have
        # distinct parameter payloads; grid 3 intentionally has none.
        context1 = b.add_context(
            dev,
            context_id=self.CONTEXT_ID,
            shared_window_base=self.SHARED_WINDOW_BASE,
            local_window_base=self.LOCAL_WINDOW_BASE,
        )
        context2 = b.add_context(
            dev,
            context_id=self.CONTEXT_ID2,
            shared_window_base=self.SHARED_WINDOW_BASE2,
            local_window_base=self.LOCAL_WINDOW_BASE2,
        )
        context3 = b.add_context(
            dev,
            context_id=self.CONTEXT_ID3,
            shared_window_base=self.SHARED_WINDOW_BASE3,
            local_window_base=self.LOCAL_WINDOW_BASE3,
        )
        grid1 = b.add_grid(
            dev,
            grid_id=1,
            context=context1,
            params_offset=self.PARAM_ADDR,
        )
        b.add_parameter_memory(
            grid1, struct.pack("<II", 0xFACE0000, 0xFACE0001)
        )
        b.add_constbank(grid1, addr=self.CONST_ADDR, size=8, bank_id=0)
        b.add_constbank(grid1, addr=self.CONST_ADDR2, size=8, bank_id=1)
        grid2 = b.add_grid(
            dev,
            grid_id=2,
            context=context2,
            params_offset=self.PARAM_ADDR2,
        )
        b.add_parameter_memory(
            grid2, struct.pack("<II", 0xFACE1000, 0xFACE1001)
        )
        b.add_constbank(grid2, addr=self.CONST_ADDR_G2, size=8, bank_id=0)
        b.add_grid(
            dev,
            grid_id=3,
            context=context3,
            params_offset=self.PARAM_ADDR3,
        )
        b.add_global_memory(self.CONST_ADDR, struct.pack("<II", 0xC0FFEE00, 0xC0FFEE01))
        b.add_global_memory(
            self.CONST_ADDR2, struct.pack("<II", 0xC0FFEE10, 0xC0FFEE11)
        )
        b.add_global_memory(
            self.CONST_ADDR_G2, struct.pack("<II", 0x6710D000, 0x6710D001)
        )

        b.add_relocated_cubin(cubin)
        b.add_global_memory(self.GLOBAL_ADDR, struct.pack("<II", 0xDEADBEEF, 0x1))
        b.add_global_memory(self.GLOBAL_ADDR2, struct.pack("<II", 0xD15EA5E0, 0x2))
        b.add_managed_memory(self.MANAGED_ADDR, struct.pack("<II", 0xCAFEBABE, 0x2))
        b.add_managed_memory(self.MANAGED_ADDR2, struct.pack("<II", 0xCAFED00D, 0x3))
        return b

    def setUp(self):
        NVGPUCoreTestCaseBase.setUp(self)
        self.core_target, self.core_process = (
            self.generate_and_load_artificial_core(self._build_full_core())
        )
        self.core_process.SetSelectedThread(self.core_process.GetThreadAtIndex(0))

    def _thread_by_name(self, name):
        for index in range(self.core_process.GetNumThreads()):
            thread = self.core_process.GetThreadAtIndex(index)
            if thread.GetName() == name:
                return thread
        self.fail(f"no thread named {name!r}")

    def _frame_for(self, name):
        return self._thread_by_name(name).GetFrameAtIndex(0)

    def _select(self, name):
        self.core_process.SetSelectedThread(self._thread_by_name(name))

    def test_load_and_plugin(self):
        """Loads as an nvgpu-core process with one thread per valid lane."""
        self.assertEqual(self.core_process.GetPluginName(), "nvgpu-core")
        self.assertEqual(self.core_process.GetState(), lldb.eStateStopped)
        self.assertEqual(
            self.core_process.GetNumThreads(), self.expected_num_threads
        )
        self.assertIn("nvptx", self.core_target.GetTriple())

    def test_target_named_after_core_file(self):
        """The target is described by its core file, not by a session name."""
        description = lldb.SBStream()
        self.core_target.GetDescription(description, lldb.eDescriptionLevelBrief)
        self.assertEqual(description.GetData(), "artificial.nvcudmp")
        self.expect("target list", substrs=["artificial.nvcudmp ( arch=nvptx64"])

    def test_all_general_registers(self):
        """R0-R254 read back per-thread formula values; RZ reads 0."""
        for spec in self.reg_threads:
            frame = self._frame_for(spec["name"])
            t = spec["t"]
            for i in range(self.NUM_R):
                self.assertEqual(
                    self.read_register(frame, f"R{i}"),
                    self.reg_value(t, i),
                    f"R{i} in thread t={t}",
                )
            self.assertEqual(self.read_register(frame, "RZ"), 0, f"RZ in thread t={t}")

    def test_register_aliases_and_composite(self):
        """SP/FP alias R1/R2, RA is the R20:R21 composite, PC/errorPC come from
        the lane/warp rows -- all distinct per thread."""
        for spec in self.reg_threads:
            frame = self._frame_for(spec["name"])
            t = spec["t"]
            self.assertEqual(self.read_register(frame, "SP"), self.reg_value(t, 1))
            self.assertEqual(self.read_register(frame, "FP"), self.reg_value(t, 2))
            self.assertEqual(
                self.read_register(frame, "RA"),
                self.reg_value(t, 20) | (self.reg_value(t, 21) << 32),
            )
            self.assertEqual(self.read_register(frame, "PC"), spec["pc"])
            self.assertEqual(self.read_register(frame, "errorPC"), spec["error_pc"])

    def test_all_uniform_registers(self):
        """UR0-UR254 read back per-thread formula values; URZ reads 0."""
        for spec in self.reg_threads:
            frame = self._frame_for(spec["name"])
            t = spec["t"]
            for i in range(self.NUM_UR):
                self.assertEqual(
                    self.read_register(frame, f"UR{i}"),
                    self.ureg_value(t, i),
                    f"UR{i} in thread t={t}",
                )
            self.assertEqual(
                self.read_register(frame, "URZ"), 0, f"URZ in thread t={t}"
            )

    def test_all_predicates(self):
        """P0-P6 follow the per-thread pattern; P7 (PT) is always 1."""
        for spec in self.reg_threads:
            frame = self._frame_for(spec["name"])
            t = spec["t"]
            for i in range(self.NUM_P):
                self.assertEqual(
                    self.read_register(frame, f"P{i}"),
                    self.pred_value(t, i),
                    f"P{i} in thread t={t}",
                )
            self.assertEqual(self.read_register(frame, "P7"), 1, "P7 (PT) is always 1")

    def test_all_uniform_predicates(self):
        """UP0-UP6 follow the per-thread pattern; UP7 (UPT) is always 1."""
        for spec in self.reg_threads:
            frame = self._frame_for(spec["name"])
            t = spec["t"]
            for i in range(self.NUM_UP):
                self.assertEqual(
                    self.read_register(frame, f"UP{i}"),
                    self.upred_value(t, i),
                    f"UP{i} in thread t={t}",
                )
            self.assertEqual(
                self.read_register(frame, "UP7"), 1, "UP7 (UPT) is always 1"
            )

    def test_all_stop_reasons(self):
        """Per-lane exceptions over every code, the SM-borrow path, an inline
        trap (SIGTRAP), and a quiet lane with no stop reason; each thread is
        located by its coordinate-derived name."""
        for entry in self.stop_threads:
            thread = self._thread_by_name(entry["name"])
            self.assertEqual(
                thread.GetStopReason(),
                entry["reason"],
                f"stop reason for {entry['name']}",
            )
            if entry["substr"] is not None:
                self.assertIn(entry["substr"], thread.GetStopDescription(256))

    def test_modules_are_nvptx64(self):
        """The core and its cubin decode as nvptx64-nvidia-cuda, so types from
        the cubin's debug info get 8-byte pointers like the target's."""
        self.assertGreater(self.core_target.GetNumModules(), 0)
        for module in self.core_target.module_iter():
            self.assertEqual(module.GetTriple(), "nvptx64-nvidia-cuda", str(module))
            int_ptr = module.GetBasicType(lldb.eBasicTypeInt).GetPointerType()
            self.assertEqual(int_ptr.GetByteSize(), 8, str(module))
    def test_cubin_symbolication(self):
        """The embedded relocated cubin symbolicates the primary thread's PC."""
        self.assertGreater(
            self.core_target.GetNumModules(), 0, "Core should load a cubin module"
        )
        frame = self._frame_for(self.reg_threads[0]["name"])
        self.assertEqual(frame.GetFunctionName(), self.SYMBOL_NAME)
        self.expect(f"image lookup -a {self.PC:#x}", substrs=[self.SYMBOL_NAME])
        self.expect(
            f"disassemble -a {self.PC:#x}", substrs=[self.SYMBOL_NAME, "MOV"]
        )

    def test_multiple_memory_sections(self):
        """Multiple global/managed sections plus per-thread shared/local; an
        absent address fails with the reader's diagnostic."""
        self.expect(
            f"memory read -p global {self.GLOBAL_ADDR:#x} "
            "--format x --size 4 -c 2",
            substrs=["0xdeadbeef 0x00000001"],
        )
        self.expect(
            f"memory read {self.GLOBAL_ADDR2:#x} --format x --size 4 -c 2",
            substrs=["0xd15ea5e0 0x00000002"],
        )
        self.expect(
            f"memory read {self.MANAGED_ADDR:#x} --format x --size 4 -c 2",
            substrs=["0xcafebabe 0x00000002"],
        )
        self.expect(
            f"memory read {self.MANAGED_ADDR2:#x} --format x --size 4 -c 2",
            substrs=["0xcafed00d 0x00000003"],
        )

        # Shared/local resolve against the selected thread.
        self._select(self.reg_threads[0]["name"])
        self.expect(
            f"memory read -p shared {self.SHARED_ADDR:#x} --format x --size 4 -c 2",
            substrs=["0xabcd0000 0xabcd0001"],
        )
        self.expect(
            f"memory read -p local {self.LOCAL_ADDR:#x} --format x --size 4 -c 1",
            substrs=["0xfeedface"],
        )
        self._select(self.reg_threads[1]["name"])
        self.expect(
            f"memory read -p shared {self.SHARED_ADDR2:#x} --format x --size 4 -c 2",
            substrs=["0xbeef0000 0xbeef0001"],
        )
        self.expect(
            f"memory read -p local {self.LOCAL_ADDR2:#x} --format x --size 4 -c 1",
            substrs=["0xfeed1111"],
        )
        self.expect(
            f"memory read -p shared {self.SHARED_ADDR:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'shared'"],
        )
        self.expect(
            f"memory read -p local {self.LOCAL_ADDR:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'local'"],
        )

        self.expect(
            f"memory read {self.ABSENT_ADDR:#x} --format x --size 4 -c 1",
            error=True,
            substrs=["core file does not contain"],
        )

    def test_multiple_const_banks_and_grids(self):
        """Constant banks are grid-scoped: a grid-1 thread sees its two banks
        but not grid 2's bank (and vice-versa); past-the-bank addresses fail."""
        self._select(self.reg_threads[0]["name"])  # grid 1
        self.expect(
            f"memory read -p const {self.CONST_ADDR:#x} --format x --size 4 -c 2",
            substrs=["0xc0ffee00 0xc0ffee01"],
        )
        self.expect(
            f"memory read -p const {self.CONST_ADDR2:#x} --format x --size 4 -c 2",
            substrs=["0xc0ffee10 0xc0ffee11"],
        )
        self.expect(
            f"memory read -p const {self.CONST_ADDR + 8:#x} --format x --size 4 -c 1",
            error=True,
            substrs=["is not within any constant bank"],
        )
        self.expect(
            f"memory read -p const {self.CONST_ADDR_G2:#x} --format x --size 4 -c 1",
            error=True,
            substrs=["is not within any constant bank"],
        )

        self._select(self.reg_threads[1]["name"])  # grid 2
        self.expect(
            f"memory read -p const {self.CONST_ADDR_G2:#x} --format x --size 4 -c 2",
            substrs=["0x6710d000 0x6710d001"],
        )
        self.expect(
            f"memory read -p const {self.CONST_ADDR:#x} --format x --size 4 -c 1",
            error=True,
            substrs=["is not within any constant bank"],
        )

    def test_parameter_memory_is_grid_scoped(self):
        """Param reads use the selected thread's grid and never fall through
        to a numerically overlapping shared-memory section."""
        self._select(self.reg_threads[0]["name"])  # grid 1
        self.expect(
            f"memory read -p param {self.PARAM_ADDR:#x} "
            "--format x --size 4 -c 2",
            substrs=["0xface0000 0xface0001"],
        )
        self.expect(
            f"memory read -p shared {self.PARAM_ADDR:#x} "
            "--format x --size 4 -c 2",
            substrs=["0xabcd0000 0xabcd0001"],
        )
        self.expect(
            f"memory read -p param {self.PARAM_ADDR2:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'param'"],
        )
        self.expect(
            f"memory read -p param {self.PARAM_ADDR + 8:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'param'"],
        )

        self._select(self.reg_threads[1]["name"])  # grid 2
        self.expect(
            f"memory read -p param {self.PARAM_ADDR2:#x} "
            "--format x --size 4 -c 2",
            substrs=["0xface1000 0xface1001"],
        )
        self.expect(
            f"memory read -p param {self.PARAM_ADDR:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'param'"],
        )

        self._select(self.trap_thread_name)  # grid 3 has no param section
        self.expect(
            f"memory read -p param {self.PARAM_ADDR3:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'param'"],
        )

    def test_generic_memory_translation(self):
        """Generic reads preserve global addresses and translate shared/local
        windows through the selected grid's context and lane hierarchy."""
        self._select(self.reg_threads[0]["name"])  # grid/context 1
        self.expect(
            f"memory read -p generic {self.GLOBAL_ADDR:#x} "
            "--format x --size 4 -c 2",
            substrs=["0xdeadbeef 0x00000001"],
        )
        self.expect(
            f"memory read -p generic "
            f"{self.SHARED_WINDOW_BASE + self.SHARED_ADDR:#x} "
            "--format x --size 4 -c 2",
            substrs=["0xabcd0000 0xabcd0001"],
        )
        self.expect(
            f"memory read -p generic "
            f"{self.LOCAL_WINDOW_BASE + self.LOCAL_ADDR:#x} "
            "--format x --size 4 -c 1",
            substrs=["0xfeedface"],
        )
        self.expect(
            f"memory read -p generic "
            f"{self.SHARED_WINDOW_BASE2 + self.SHARED_ADDR2:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'generic'"],
        )
        self.expect(
            f"memory read -p generic "
            f"{self.SHARED_WINDOW_BASE + self.SHARED_ADDR + 8:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'generic'"],
        )

        self._select(self.reg_threads[1]["name"])  # grid/context 2
        self.expect(
            f"memory read -p generic "
            f"{self.SHARED_WINDOW_BASE2 + self.SHARED_ADDR2:#x} "
            "--format x --size 4 -c 2",
            substrs=["0xbeef0000 0xbeef0001"],
        )
        self.expect(
            f"memory read -p generic "
            f"{self.LOCAL_WINDOW_BASE2 + self.LOCAL_ADDR2:#x} "
            "--format x --size 4 -c 1",
            substrs=["0xfeed1111"],
        )
        self.expect(
            f"memory read -p generic "
            f"{self.SHARED_WINDOW_BASE + self.SHARED_ADDR:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'generic'"],
        )

        # This lane belongs to context 2 but has no local-memory leaf.
        self._select(self.grid2_no_local_thread_name)
        self.expect(
            f"memory read -p generic "
            f"{self.LOCAL_WINDOW_BASE2 + self.LOCAL_ADDR2:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'generic'"],
        )
        self.expect(
            f"memory read -p generic {self.ABSENT_ADDR:#x} "
            "--format x --size 4 -c 1",
            error=True,
            substrs=["does not contain address space 'generic'"],
        )
