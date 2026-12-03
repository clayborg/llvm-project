"""
Loading an NVIDIA GPU core regenerated at the path of a core that the same
debugger loaded before.

A regenerated core at the same path with the same modification time must read
its own state, section layout, and cubin bytes rather than reusing modules
cached from the earlier core. Its cubin modules are images read out of the
core, not the core file, so none of them is named after it.
"""

import os
import pathlib

import lldb

from lldbsuite.test.tools.gpu.nvgpu_core_testcase import NVGPUCoreTestCaseBase
from lldbsuite.test.tools.gpu.nvgpu_core_builder import (
    NVGPUCoreBuilder,
    with_inverted_code,
)


class TestNVGPUArtificialCoreRegenerated(NVGPUCoreTestCaseBase):
    CUBIN_PATH = "../disass/elfv8.cubin"
    OTHER_CUBIN_PATH = "../disass/elfv7.cubin"
    LANE_PC = 0x00007FFFCF280300  # acosf in elfv8.cubin
    CODE_SIZE = 16  # One SASS instruction.
    GLOBAL_ADDR = 0x100000000
    CORE_NAME = "regenerated.nvcudmp"

    def _builder(self, cubin, *, pc=LANE_PC, r0=0, global_mem=None):
        """A one-thread core, stopped at ``pc``, that embeds ``cubin``."""
        b = NVGPUCoreBuilder()
        dev = b.add_device(num_regs_per_lane=32)
        sm = b.add_sm(dev, sm_id=0)
        cta = b.add_cta(sm, block_idx=(0, 0, 0))
        warp = b.add_warp(cta, valid_lanes_mask=1, active_lanes_mask=1)
        lane = b.add_lane(warp, lane_id=0, pc=pc)
        b.set_lane_registers(lane, [r0] + [0] * 31)
        if global_mem is not None:
            addr, data = global_mem
            b.add_global_memory(addr, data)
        b.add_relocated_cubin(cubin)
        return b

    def _regenerate_with_same_mtime(self, core_path, builder, mtime_ns):
        """Write a new core to ``core_path`` as a fresh file with ``mtime_ns``."""
        # Write the new core to a new file rather than over the old one, which
        # the old target's modules may still map. Give it the old core's
        # modification time, as a core regenerated within the file system's
        # timestamp resolution, or copied with its time kept, would have.
        os.remove(core_path)
        self.assertEqual(
            self.generate_artificial_core(builder, name=self.CORE_NAME),
            core_path,
        )
        os.utime(core_path, ns=(mtime_ns, mtime_ns))
        self.assertEqual(os.stat(core_path).st_mtime_ns, mtime_ns)

    def _cubin_module_names(self, target):
        """The names of the target's cubin modules, after checking that none
        of them is a path."""
        names = []
        for cubin in self.cubin_modules(target):
            file_spec = cubin.GetFileSpec()
            self.assertFalse(
                file_spec.GetDirectory(),
                f"cubin module {file_spec} is named after a file",
            )
            names.append(file_spec.GetFilename())
        return names

    def _code_at_lane_pc(self, target):
        """The code at LANE_PC, as the target's cubin module holds it."""
        address = target.ResolveLoadAddress(self.LANE_PC)
        section = address.GetSection()
        self.assertTrue(section.IsValid(), "no cubin section holds LANE_PC")
        data = section.GetSectionData(address.GetOffset(), self.CODE_SIZE)
        error = lldb.SBError()
        code = data.ReadRawData(error, 0, self.CODE_SIZE)
        self.assertSuccess(error)
        return code

    def test_regenerated_core_gets_its_own_cubin(self):
        """A core regenerated at the same path with the same modification
        time, whose cubin has the same size but different code, gets a cubin
        module made from the new core."""
        cubin = pathlib.Path(self.getSourcePath(self.CUBIN_PATH)).read_bytes()
        core_path = self.generate_artificial_core(
            self._builder(cubin), name=self.CORE_NAME
        )
        target, _ = self.load_core(core_path)
        old_code = self._code_at_lane_pc(target)
        old_mtime_ns = os.stat(core_path).st_mtime_ns

        new_cubin = with_inverted_code(cubin, self.LANE_PC, self.CODE_SIZE)
        self._regenerate_with_same_mtime(
            core_path, self._builder(new_cubin), old_mtime_ns
        )

        # load_core deletes the old target first.
        target, _ = self.load_core(core_path)
        self.assertEqual(
            self._code_at_lane_pc(target),
            bytes(byte ^ 0xFF for byte in old_code),
            "the regenerated core's cubin module holds the old core's code",
        )

    def test_regenerated_core_names_its_own_cubins(self):
        """Cubin modules are named after their cubins, not the core file, and a
        core regenerated at the same path with the same modification time gets
        modules for the cubins it holds."""
        cubin = pathlib.Path(self.getSourcePath(self.CUBIN_PATH)).read_bytes()
        other_cubin = pathlib.Path(
            self.getSourcePath(self.OTHER_CUBIN_PATH)
        ).read_bytes()
        core_path = self.generate_artificial_core(
            self._builder(cubin), name=self.CORE_NAME
        )
        target, _ = self.load_core(core_path)
        self.assertEqual(self._cubin_module_names(target), ["acos.cubin"])
        old_mtime_ns = os.stat(core_path).st_mtime_ns

        builder = self._builder(cubin)
        builder.add_relocated_cubin(other_cubin)
        self._regenerate_with_same_mtime(core_path, builder, old_mtime_ns)

        target, _ = self.load_core(core_path)
        self.assertEqual(
            self._cubin_module_names(target),
            ["acos.cubin", "memcpyDtoD3D_alignedSrcDst.cubin"],
            "the regenerated core's cubin modules are the old core's",
        )

    def test_regenerated_core_gets_its_own_state(self):
        """A core regenerated at the same path with the same modification
        time and file size, but different lane PC and registers, reads its
        own state rather than the earlier core's cached core module."""
        cubin = pathlib.Path(self.getSourcePath(self.CUBIN_PATH)).read_bytes()
        old_pc = self.LANE_PC
        new_pc = self.LANE_PC + self.CODE_SIZE
        old_r0 = 0x11111111
        new_r0 = 0x22222222

        core_path = self.generate_artificial_core(
            self._builder(cubin, pc=old_pc, r0=old_r0), name=self.CORE_NAME
        )
        _, process = self.load_core(core_path)
        frame = process.GetThreadAtIndex(0).GetFrameAtIndex(0)
        self.assertEqual(self.read_register(frame, "PC"), old_pc)
        self.assertEqual(self.read_register(frame, "R0"), old_r0)

        old_stat = os.stat(core_path)
        self._regenerate_with_same_mtime(
            core_path,
            self._builder(cubin, pc=new_pc, r0=new_r0),
            old_stat.st_mtime_ns,
        )
        self.assertEqual(os.stat(core_path).st_size, old_stat.st_size)

        _, process = self.load_core(core_path)
        frame = process.GetThreadAtIndex(0).GetFrameAtIndex(0)
        self.assertEqual(
            self.read_register(frame, "PC"),
            new_pc,
            "the regenerated core reports the old core's PC",
        )
        self.assertEqual(
            self.read_register(frame, "R0"),
            new_r0,
            "the regenerated core reports the old core's R0",
        )

    def test_regenerated_core_with_shifted_cubin_offset(self):
        """A core regenerated at the same path with the same modification
        time whose cubin sits at a different file offset still loads that
        cubin and any added sections."""
        cubin = pathlib.Path(self.getSourcePath(self.CUBIN_PATH)).read_bytes()
        core_path = self.generate_artificial_core(
            self._builder(cubin), name=self.CORE_NAME
        )
        target, _ = self.load_core(core_path)
        old_code = self._code_at_lane_pc(target)
        old_stat = os.stat(core_path)

        # Adding a global memory section shifts the cubin section's file offset
        # and grows the core file.
        payload = b"\xde\xad\xbe\xef" * 64
        new_cubin = with_inverted_code(cubin, self.LANE_PC, self.CODE_SIZE)
        self._regenerate_with_same_mtime(
            core_path,
            self._builder(new_cubin, global_mem=(self.GLOBAL_ADDR, payload)),
            old_stat.st_mtime_ns,
        )
        self.assertNotEqual(os.stat(core_path).st_size, old_stat.st_size)

        target, _ = self.load_core(core_path)
        self.assertEqual(
            self._code_at_lane_pc(target),
            bytes(byte ^ 0xFF for byte in old_code),
            "the regenerated core's cubin was not loaded from its new offset",
        )
        self.assertEqual(
            self.read_gpu_memory(self.GLOBAL_ADDR, "global", len(payload)),
            payload,
            "the regenerated core's added global memory is missing",
        )
