"""Save Linux ELF cores and read them back with LLDB and llvm-readobj."""

import json
import os
import struct
import subprocess

import lldb
from lldbsuite.test import configuration, lldbutil
from lldbsuite.test.decorators import (
    skipUnlessArch,
    skipUnlessPlatform,
)
from lldbsuite.test.lldbtest import TestBase

PATTERN = b"ELF core file test pattern\0"


@skipUnlessArch("x86_64")
@skipUnlessPlatform(["linux"])
class ProcessSaveCoreELFTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def run_to_breakpoint(self):
        self.build()
        return lldbutil.run_to_source_breakpoint(
            self, "// break here", lldb.SBFileSpec("main.cpp")
        )

    def save_core(self, process, name):
        path = self.getBuildArtifact(name)
        options = lldb.SBSaveCoreOptions()
        options.SetOutputFile(lldb.SBFileSpec(path))
        options.SetStyle(lldb.eSaveCoreFull)
        self.assertSuccess(options.SetPluginName("elf"))
        self.assertSuccess(process.SaveCore(options))
        return path

    def load_core(self, path):
        # Discover the executable and shared libraries from the core alone.
        target = self.dbg.CreateTarget(None)
        error = lldb.SBError()
        process = target.LoadCore(path, error)
        self.assertSuccess(error)
        self.assertIn("linux", target.GetTriple())
        return process

    def read_elf(self, path):
        readobj = os.path.join(configuration.llvm_tools_dir, "llvm-readobj")
        output = subprocess.check_output(
            [
                readobj,
                "--elf-output-style=JSON",
                "--file-headers",
                "--program-headers",
                "--notes",
                path,
            ]
        )
        (elf,) = json.loads(output)
        self.assertEqual(elf["FileSummary"]["Format"], "elf64-x86-64")
        self.assertIn("Core", elf["ElfHeader"]["Type"])
        headers = [item["ProgramHeader"] for item in elf["ProgramHeaders"]]
        self.assertEqual(headers[0]["Type"]["Name"], "PT_NOTE")
        last_end = 0
        for load in headers[1:]:
            self.assertEqual(load["Type"]["Name"], "PT_LOAD")
            address = load["VirtualAddress"]
            self.assertGreaterEqual(address, last_end)
            last_end = address + load["MemSize"]
            self.assertLessEqual(load["FileSize"], load["MemSize"])
            self.assertEqual(load["Alignment"], 4096)
            self.assertEqual(load["Offset"] % 4096, address % 4096)
        (section,) = elf["NoteSections"]
        notes = section["NoteSection"]["Notes"]
        self.assertTrue(notes[0]["Type"].startswith("NT_PRSTATUS"))
        return headers[1:], notes

    def pointer(self, target, name):
        value = target.FindFirstGlobalVariable(name)
        self.assertTrue(value.IsValid(), name)
        return value.GetValueAsUnsigned()

    def check_memory(self, process, address, expected=PATTERN):
        error = lldb.SBError()
        data = process.ReadMemory(address, len(expected), error)
        self.assertSuccess(error)
        self.assertEqual(data, expected)

    def check_threads(self, core, threads):
        self.assertEqual(core.GetNumThreads(), len(threads))
        for thread in threads:
            saved = core.GetThreadByID(thread.GetThreadID())
            self.assertTrue(saved.IsValid())
            for registers, required in [
                (lldbutil.get_GPRs, {"rip", "rsp", "rflags", "rax", "fs_base"}),
                (lldbutil.get_FPRs, {"st0", "mxcsr", "xmm0", "xmm15"}),
            ]:
                # The live process exposes a full x87 tag word. The core
                # exposes the abridged FXSAVE form.
                expected = {
                    reg.GetName(): reg.GetValue()
                    for reg in registers(thread.frame[0])
                    if reg.GetName() != "ftag"
                }
                actual = {
                    reg.GetName(): reg.GetValue()
                    for reg in registers(saved.frame[0])
                    if reg.GetName() in expected
                }
                self.assertTrue(required <= actual.keys())
                for name, value in actual.items():
                    self.assertEqual(value, expected[name], name)

    def check_modules(self, core, target):
        saved = {
            m.GetFileSpec().GetFilename(): m.GetUUIDString()
            for m in core.GetTarget().modules
        }
        for module in target.modules:
            name = module.GetFileSpec().GetFilename()
            self.assertIn(name, saved)
            self.assertEqual(saved[name], module.GetUUIDString(), name)

    def check_file_offset(self, notes, address):
        (nt_file,) = [note for note in notes if note["Type"].startswith("NT_FILE")]
        (mapping,) = [m for m in nt_file["Mappings"] if m["Start"] == address]
        self.assertEqual(mapping["Offset"] * nt_file["Page Size"], 0x100002000)

    def test_save_full(self):
        target, process, thread, _ = self.run_to_breakpoint()
        path = self.save_core(process, "full.core")
        loads, notes = self.read_elf(path)
        types = [note["Type"].split()[0] for note in notes]
        self.assertEqual(types.count("NT_PRSTATUS"), 3)
        self.assertEqual(types.count("NT_FPREGSET"), 3)
        for kind in ("NT_PRPSINFO", "NT_FILE", "NT_AUXV"):
            self.assertEqual(types.count(kind), 1)
        for note in notes:
            kind = note["Type"].split()[0]
            if kind == "NT_X86_XSTATE":
                self.assertEqual(note["Owner"], "LINUX")
                data = bytes(note["Description data"]["Bytes"])
                self.assertEqual(len(data), 832)
                for offset in (464, 512):  # XCR0 and XSTATE_BV
                    self.assertEqual(struct.unpack_from("<Q", data, offset)[0], 7)
            elif kind == "NT_FILE":
                files = note["Mappings"]
                self.assertEqual(note["Page Size"], 4096)
                header = target.GetModuleAtIndex(0).GetObjectFileHeaderAddress()
                self.assertIn(
                    (header.GetLoadAddress(target), 0),
                    [(f["Start"], f["Offset"]) for f in files],
                )

        self.assertFalse(any(note["Owner"] == "LLDB" for note in notes))
        self.check_file_offset(notes, self.pointer(target, "g_file_mapping"))
        if not lldb.remote_platform:
            pid = process.GetProcessID()
            with open(f"/proc/{pid}/auxv", "rb") as f:
                self.assertEqual(
                    bytes(notes[types.index("NT_AUXV")]["Description data"]["Bytes"]),
                    f.read(),
                )

        core = self.load_core(path)
        self.assertEqual(core.GetProcessID(), process.GetProcessID())
        self.check_threads(core, list(process))
        self.check_modules(core, target)
        self.assertEqual(core.GetThreadAtIndex(0).GetThreadID(), thread.GetThreadID())
        self.assertEqual(
            core.GetThreadAtIndex(0).GetStopReasonDataAtIndex(0), 5
        )  # SIGTRAP
        # Check pr_cursig directly. Older readers display "signal 0" for
        # threads without a stop reason.
        signals = [
            struct.unpack_from("<h", bytes(note["Description data"]["Bytes"]), 12)[0]
            for note in notes
            if note["Type"].startswith("NT_PRSTATUS")
        ]
        self.assertEqual(signals, [5, 0, 0])

        # A full save preserves every VMA, including stack space below SP
        # and inaccessible reservations. Holes still count towards p_filesz.
        regions = list(process.GetMemoryRegions())
        self.assertEqual(len(loads), len(regions))
        size = os.stat(path).st_size
        for load, region in zip(loads, regions):
            self.assertEqual(load["VirtualAddress"], region.GetRegionBase())
            self.assertEqual(
                load["MemSize"], region.GetRegionEnd() - region.GetRegionBase()
            )
            self.assertEqual(load["FileSize"], load["MemSize"])
            self.assertLessEqual(load["Offset"] + load["FileSize"], size)
            saved = lldb.SBMemoryRegionInfo()
            self.assertSuccess(core.GetMemoryRegionInfo(region.GetRegionBase(), saved))
            self.assertEqual(saved.IsReadable(), region.IsReadable())
            self.assertEqual(saved.IsWritable(), region.IsWritable())
            self.assertEqual(saved.IsExecutable(), region.IsExecutable())
            if (region.GetName() or "").startswith("/"):
                self.assertEqual(saved.GetName(), region.GetName())
        for name in ("g_heap", "g_readwrite_region", "g_readonly_region"):
            self.check_memory(core, self.pointer(target, name))
        self.check_memory(
            core, self.pointer(target, "g_no_access_region"), bytes(4096)
        )
        mapping = self.pointer(target, "g_file_mapping")
        self.check_memory(core, mapping)
        self.check_memory(core, mapping + 4096, bytes(3 * 4096))

    def test_resave_core(self):
        """Recover mapped files from NT_FILE after the inferior exits."""
        target, process, _, _ = self.run_to_breakpoint()
        file_mapping = self.pointer(target, "g_file_mapping")
        heap = self.pointer(target, "g_heap")
        path = self.save_core(process, "full.core")
        self.assertSuccess(process.Kill())
        core = self.load_core(path)
        copy = self.save_core(core, "copy.core")
        _, notes = self.read_elf(copy)
        self.check_file_offset(notes, file_mapping)
        reloaded = self.load_core(copy)
        self.check_modules(reloaded, core.GetTarget())
        self.check_threads(reloaded, list(core))
        self.check_memory(reloaded, heap)

    def test_save_default(self):
        """ELF defaults to a full save. An unspecified format stays Minidump."""
        target, process, _, _ = self.run_to_breakpoint()
        path = self.getBuildArtifact("default.core")
        self.runCmd(f"process save-core --plugin-name=elf {path}")
        self.read_elf(path)
        core = self.load_core(path)
        self.check_modules(core, target)
        self.check_memory(core, self.pointer(target, "g_heap"))
        self.check_memory(core, self.pointer(target, "g_readwrite_region"))
        self.check_memory(core, self.pointer(target, "g_readonly_region"))

        dump = self.getBuildArtifact("default.dmp")
        self.runCmd(f"process save-core {dump}")
        with open(dump, "rb") as f:
            self.assertEqual(f.read(4), b"MDMP")

    def test_reject_partial_saves(self):
        """A rejected filter must never expose memory or replace the file."""
        target, process, thread, _ = self.run_to_breakpoint()
        path = self.getBuildArtifact("existing.core")
        with open(path, "wb") as f:
            f.write(PATTERN)

        def check_rejected(options):
            self.assertSuccess(options.SetPluginName("elf"))
            options.SetOutputFile(lldb.SBFileSpec(path))
            error = process.SaveCore(options)
            self.assertTrue(error.Fail())
            self.assertIn("full save", error.GetCString())
            with open(path, "rb") as f:
                self.assertEqual(f.read(), PATTERN)

        for style in (
            lldb.eSaveCoreStackOnly,
            lldb.eSaveCoreDirtyOnly,
            lldb.eSaveCoreCustomOnly,
        ):
            options = lldb.SBSaveCoreOptions()
            options.SetStyle(style)
            check_rejected(options)

        # Filters also restrict an otherwise unspecified request.
        options = lldb.SBSaveCoreOptions()
        self.assertSuccess(options.AddThread(thread))
        check_rejected(options)
        region = lldb.SBMemoryRegionInfo()
        self.assertSuccess(
            process.GetMemoryRegionInfo(self.pointer(target, "g_heap"), region)
        )
        options = lldb.SBSaveCoreOptions()
        self.assertSuccess(options.AddMemoryRegionToSave(region))
        check_rejected(options)

    def test_save_crash(self):
        """A fault on a worker thread must preserve the thread and fault address."""
        self.build()
        target = self.createTestTarget()
        process = target.LaunchSimple(
            ["crash"], None, self.get_process_working_directory()
        )
        self.assertState(process.GetState(), lldb.eStateStopped)
        thread = process.GetSelectedThread()
        self.assertEqual(thread.GetStopReason(), lldb.eStopReasonSignal)
        path = self.save_core(process, "crash.core")
        core = self.load_core(path)
        saved = core.GetSelectedThread()
        self.assertEqual(saved, core.GetThreadAtIndex(0))
        self.assertEqual(saved.GetThreadID(), thread.GetThreadID())
        self.assertEqual(saved.GetStopReason(), lldb.eStopReasonSignal)
        self.assertEqual(saved.GetStopReasonDataAtIndex(0), 11)  # SIGSEGV
        self.assertIn("fault address=0x0", saved.GetStopDescription(256))
        self.assertEqual(saved.frame[0].GetFunctionName(), "worker(int)")
