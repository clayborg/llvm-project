"""
Loading the cubin modules of an NVIDIA GPU core.

A core can embed thousands of cubins, and each load notification re-probes
language runtimes and breakpoints against every loaded module, so the reader
announces all cubin modules together, once, after their load addresses are
set. It names each cubin module, and loads its sections, as live debugging
does for the cubins it reads from the GPU.
"""

import pathlib
import struct

import lldb

from lldbsuite.test.tools.gpu.nvgpu_core_testcase import NVGPUCoreTestCaseBase
from lldbsuite.test.tools.gpu.nvgpu_core_builder import NVGPUCoreBuilder

SHF_ALLOC = 0x2
SHT_SYMTAB = 2
STT_FUNC = 2


def without_loadable_sections(cubin):
    """Clear SHF_ALLOC on every section and drop the program headers, so the
    cubin still parses but none of its sections gets a load address."""
    b = bytearray(cubin)
    struct.pack_into("<H", b, 0x38, 0)  # e_phnum
    (shoff,) = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", b, 0x3A)
    for i in range(shnum):
        flags_offset = shoff + i * shentsize + 8
        (flags,) = struct.unpack_from("<Q", b, flags_offset)
        struct.pack_into("<Q", b, flags_offset, flags & ~SHF_ALLOC)
    return bytes(b)


def symbol_table_headers(cubin):
    """The offsets of the section headers of a cubin's symbol tables."""
    (shoff,) = struct.unpack_from("<Q", cubin, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", cubin, 0x3A)
    for header in range(shoff, shoff + shnum * shentsize, shentsize):
        (sh_type,) = struct.unpack_from("<I", cubin, header + 4)
        if sh_type == SHT_SYMTAB:
            yield header


def without_functions(cubin):
    """Make every function symbol untyped, so that the cubin has no kernel or
    other function to be named after."""
    b = bytearray(cubin)
    for header in symbol_table_headers(b):
        offset, size = struct.unpack_from("<QQ", b, header + 24)
        (entsize,) = struct.unpack_from("<Q", b, header + 56)
        for symbol in range(offset, offset + size, entsize):
            if b[symbol + 4] & 0xF == STT_FUNC:
                b[symbol + 4] &= 0xF0  # STT_NOTYPE, keeping the binding
    return bytes(b)


def with_unreadable_symbol_table(cubin):
    """Make the symbol table one byte longer than a whole number of symbols,
    so that it cannot be read."""
    b = bytearray(cubin)
    for header in symbol_table_headers(b):
        (size,) = struct.unpack_from("<Q", b, header + 32)
        struct.pack_into("<Q", b, header + 32, size + 1)
    return bytes(b)


class TestNVGPUArtificialModuleLoad(NVGPUCoreTestCaseBase):
    CUBIN_PATHS = ("../disass/elfv7.cubin", "../disass/elfv8.cubin")
    LANE_PC = 0x00007FFFCF280300  # acosf in elfv8.cubin

    def _builder(self):
        """A one-thread core embedding both cubin fixtures, plus a copy of
        one that has no loadable sections."""
        b = NVGPUCoreBuilder()
        dev = b.add_device(num_regs_per_lane=32)
        sm = b.add_sm(dev, sm_id=0)
        cta = b.add_cta(sm, block_idx=(0, 0, 0))
        warp = b.add_warp(cta, valid_lanes_mask=1, active_lanes_mask=1)
        lane = b.add_lane(warp, lane_id=0, pc=self.LANE_PC)
        b.set_lane_registers(lane, [0] * 32)
        cubins = [
            pathlib.Path(self.getSourcePath(path)).read_bytes()
            for path in self.CUBIN_PATHS
        ]
        for cubin in cubins:
            b.add_relocated_cubin(cubin)
        b.add_relocated_cubin(without_loadable_sections(cubins[0]))
        return b

    def test_cubins_are_announced_once_after_loading(self):
        """All cubin modules, loadable or not, arrive in a single
        modules-loaded event."""
        listener = lldb.SBListener("module-load-events")
        listener.StartListeningForEventClass(
            self.dbg,
            lldb.SBTarget.GetBroadcasterClassName(),
            lldb.SBTarget.eBroadcastBitModulesLoaded,
        )
        target, _ = self.generate_and_load_artificial_core(
            self._builder(), name="moduleload.nvcudmp"
        )

        cubins = self.cubin_modules(target)
        self.assertEqual(len(cubins), len(self.CUBIN_PATHS) + 1)

        events_with_cubins = []
        event = lldb.SBEvent()
        while listener.GetNextEvent(event):
            modules = [
                lldb.SBTarget.GetModuleAtIndexFromEvent(i, event)
                for i in range(lldb.SBTarget.GetNumModulesFromEvent(event))
            ]
            if any(m in cubins for m in modules):
                events_with_cubins.append(modules)

        self.assertEqual(len(events_with_cubins), 1, "cubins announced more than once")
        for cubin in cubins:
            self.assertIn(cubin, events_with_cubins[0], "a cubin was never announced")

    def test_cubin_modules_are_named_after_their_cubins(self):
        """Each cubin module is named after its cubin's source file or first
        kernel, with a suffix on the second cubin to get the same name, or
        else after the cubin's place in the core, as is a cubin whose symbol
        table cannot be read. A suffix skips any name already given out. A
        cubin that does not parse becomes no module."""
        elfv7, elfv8 = (
            pathlib.Path(self.getSourcePath(path)).read_bytes()
            for path in self.CUBIN_PATHS
        )
        builder = self._builder()
        builder.add_relocated_cubin(without_functions(without_loadable_sections(elfv7)))
        builder.add_relocated_cubin(
            with_unreadable_symbol_table(without_loadable_sections(elfv7))
        )
        builder.add_relocated_cubin(b"not a cubin")
        # Copies of elfv8.cubin compiled, as far as their debug information
        # says, from ac-2.cu, then twice from ac.cu.
        for source in (b"ac-2.cu", b"./ac.cu", b"./ac.cu"):
            builder.add_relocated_cubin(
                without_loadable_sections(elfv8.replace(b"acos.cu\0", source + b"\0"))
            )
        target, _ = self.generate_and_load_artificial_core(
            builder, name="modulenames.nvcudmp"
        )
        self.assertEqual(
            [cubin.GetFileSpec().GetFilename() for cubin in self.cubin_modules(target)],
            [
                # elfv7.cubin has no compile unit: its first kernel.
                "memcpyDtoD3D_alignedSrcDst.cubin",
                # elfv8.cubin's compile unit is acos.cu.
                "acos.cubin",
                # The copy of elfv7.cubin with no loadable sections.
                "memcpyDtoD3D_alignedSrcDst-2.cubin",
                # The copy with no functions either, the core's fourth cubin.
                "cuda_elf_3.cubin",
                # The copy whose symbol table cannot be read.
                "cuda_elf_4.cubin",
                "ac-2.cubin",
                "ac.cubin",
                # Not the "ac-2.cubin" that ac-2.cu already has.
                "ac-3.cubin",
            ],
        )

    def test_cubins_load_the_sections_live_debugging_loads(self):
        """A cubin's allocated sections that have addresses are loaded at them,
        and its sections and segments at address 0, such as a kernel's
        constant bank, are not. Neither are the sections of the copy of a
        cubin that are not allocated, so the copy does not hide the cubin."""
        target, _ = self.generate_and_load_artificial_core(
            self._builder(), name="modulesections.nvcudmp"
        )

        acos = target.FindModule(lldb.SBFileSpec("acos.cubin", False))
        self.assertTrue(acos.IsValid(), "elfv8.cubin has no module")
        code = acos.FindSection(".text.acosf")
        self.assertTrue(code.IsValid(), "elfv8.cubin has no .text.acosf")
        self.assertNotEqual(code.GetFileAddress(), lldb.LLDB_INVALID_ADDRESS)
        self.assertEqual(code.GetLoadAddress(target), code.GetFileAddress())
        constant_bank = acos.FindSection(".nv.constant0._Z9acos_main10acosParams")
        self.assertTrue(constant_bank.IsValid(), "elfv8.cubin has no constant bank")
        self.assertEqual(
            constant_bank.GetLoadAddress(target), lldb.LLDB_INVALID_ADDRESS
        )
        # The header address that `image list` shows is in a segment at 0.
        self.assertEqual(
            acos.GetObjectFileHeaderAddress().GetLoadAddress(target),
            lldb.LLDB_INVALID_ADDRESS,
        )

        kernel = ".text.memcpyDtoD3D_alignedSrcDst"
        cubin = target.FindModule(
            lldb.SBFileSpec("memcpyDtoD3D_alignedSrcDst.cubin", False)
        )
        copy = target.FindModule(
            lldb.SBFileSpec("memcpyDtoD3D_alignedSrcDst-2.cubin", False)
        )
        self.assertTrue(cubin.IsValid(), "elfv7.cubin has no module")
        self.assertTrue(copy.IsValid(), "the copy of elfv7.cubin has no module")
        code = cubin.FindSection(kernel)
        self.assertTrue(code.IsValid(), f"elfv7.cubin has no {kernel}")
        self.assertNotEqual(code.GetFileAddress(), lldb.LLDB_INVALID_ADDRESS)
        self.assertEqual(code.GetLoadAddress(target), code.GetFileAddress())
        copy_code = copy.FindSection(kernel)
        self.assertTrue(copy_code.IsValid(), f"the copy of elfv7.cubin has no {kernel}")
        self.assertEqual(copy_code.GetLoadAddress(target), lldb.LLDB_INVALID_ADDRESS)
        self.assertEqual(
            target.ResolveLoadAddress(code.GetFileAddress()).GetModule(), cubin
        )
