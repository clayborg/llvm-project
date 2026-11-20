"""
Tests for DynamicLoaderGDBRemoteGPU loading, unloading, and reloading GPU
modules, both in-memory and file-backed.
"""

import json
import re

import lldb
from lldbsuite.support import seven
from lldbsuite.test.gdbclientutils import (
    MockGDBServer,
    MockGDBServerResponder,
    escape_binary,
    hex_encode_bytes,
)
from lldbsuite.test.lldbtest import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase


# Two code sections, three symbols, and debug information for "struct Foo".
ELF_TEMPLATE = """--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2LSB
  Type:    ET_DYN
  Machine: EM_X86_64
Sections:
  - Name:         .text
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:      0x0
    AddressAlign: 0x4
    Content:      "c3c3c3c3"
  - Name:         .text.second
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:      0x10
    AddressAlign: 0x10
    Content:      "c3c3c3c3"
ProgramHeaders:
  - Type:     PT_LOAD
    Flags:    [ PF_X, PF_R ]
    VAddr:    0x0
    Align:    0x10
    FirstSec: .text
    LastSec:  .text.second
Symbols:
  - Name:    kernel_fn
    Type:    STT_FUNC
    Section: .text
    Binding: STB_GLOBAL
    Value:   0x0
    Size:    0x4
  - Name:    {extra_sym}
    Type:    STT_FUNC
    Section: .text
    Binding: STB_GLOBAL
    Value:   0x2
    Size:    0x2
  - Name:    second_fn
    Type:    STT_FUNC
    Section: .text.second
    Binding: STB_GLOBAL
    Value:   0x10
    Size:    0x4
DWARF:
  debug_abbrev:
    - Table:
        - Code:     0x1
          Tag:      DW_TAG_compile_unit
          Children: DW_CHILDREN_yes
          Attributes:
            - Attribute: DW_AT_language
              Form:      DW_FORM_data2
        - Code:     0x2
          Tag:      DW_TAG_structure_type
          Children: DW_CHILDREN_no
          Attributes:
            - Attribute: DW_AT_name
              Form:      DW_FORM_string
            - Attribute: DW_AT_byte_size
              Form:      DW_FORM_data1
  debug_info:
    - Version:  4
      AddrSize: 8
      Entries:
        - AbbrCode: 0x1
          Values:
            - Value: 0xC # DW_LANG_C99
        - AbbrCode: 0x2
          Values:
            - CStr:  Foo
            - Value: 0x4
        - AbbrCode: 0x0
"""


class CPUPluginResponder(MockGDBServerResponder):
    """Mock CPU server advertising a GPU plug-in and serving in-memory ELFs."""

    def __init__(self, gpu_connect_url):
        super().__init__()
        self.gpu_connect_url = gpu_connect_url
        self.memory_regions = {}

    def add_memory_image(self, address, data):
        self.memory_regions[address] = data

    def qSupported(self, client_supported):
        return super().qSupported(client_supported) + ";gpu-plugins+"

    def readMemory(self, addr, length):
        for base, data in self.memory_regions.items():
            if base <= addr and addr + length <= base + len(data):
                offset = addr - base
                chunk = data[offset : offset + length]
                return hex_encode_bytes(seven.bitcast_to_string(chunk))
        return "E01"

    def other(self, packet):
        if packet == "jGPUPluginInitialize":
            actions = [
                {
                    "plugin_name": "mock-gpu",
                    "session_name": "Mock GPU Session",
                    "identifier": 1,
                    "breakpoints": [],
                    "connect_info": {
                        "connect_url": self.gpu_connect_url,
                        "synchronous": True,
                        "copy_cpu_breakpoints_during_attaching": False,
                    },
                    "wait_for_gpu_process_to_stop": False,
                    "load_libraries": False,
                    "resume_gpu_process": False,
                    "wait_for_gpu_process_to_resume": False,
                    "symbol_names": [],
                }
            ]
            return escape_binary(json.dumps(actions))
        return super().other(packet)


class GPUDyldResponder(MockGDBServerResponder):
    """Mock GPU GDB server speaking DynamicLoaderGDBRemoteGPU packets."""

    def __init__(self):
        super().__init__()
        self.dyld_replies = []
        self.stop_replies = []

    def queue_dyld_stop(self, library_infos):
        # Follow the dyld stop with a plain stop so Continue() returns after
        # lldb processes the library update and auto-resumes.
        self.dyld_replies.append(library_infos)
        self.stop_replies.extend(["T05thread:1;reason:dyld;", "T05thread:1;"])

    def qSupported(self, client_supported):
        return super().qSupported(client_supported) + ";lldb-settings+"

    def qHostInfo(self):
        return f"triple:{hex_encode_bytes('x86_64-pc-linux')};ptrsize:8;endian:little;"

    def qfThreadInfo(self):
        return "m1"

    def qsThreadInfo(self):
        return "l"

    def setBreakpoint(self, packet):
        return "OK"

    def cont(self):
        if self.stop_replies:
            return self.stop_replies.pop(0)
        return "T05thread:1;"

    def vCont(self, packet):
        return self.cont()

    def other(self, packet):
        if packet.startswith("z"):
            return "OK"
        if packet == "jLLDBSettings":
            settings = {
                "dyld_plugin_name": "gdb-remote-gpu",
                "gpu_plugin_name": "mock-gpu",
                "send_dyld_packet_to_gpu": True,
            }
            return escape_binary(json.dumps(settings))
        if packet.startswith("jGPUPluginGetDynamicLoaderLibraryInfo:"):
            infos = self.dyld_replies.pop(0) if self.dyld_replies else []
            return escape_binary(json.dumps({"library_infos": infos}))
        return super().other(packet)


class TestDynamicLoaderGDBRemoteGPU(GDBRemoteTestBase):
    def setUp(self):
        super().setUp()
        self.gpu_server = MockGDBServer(self.server_socket_class())
        self.gpu_server.start()
        self.gpu_responder = GPUDyldResponder()
        self.gpu_server.responder = self.gpu_responder
        self.cpu_responder = CPUPluginResponder(self.gpu_server.get_connect_url())
        self.server.responder = self.cpu_responder
        self.gpu_target = None
        self.gpu_process = None
        self.cpu_target = None
        self.cpu_process = None

    def tearDown(self):
        if self.gpu_process and self.gpu_process.IsValid():
            self.gpu_process.Kill()
        if self.cpu_process and self.cpu_process.IsValid():
            self.cpu_process.Kill()
        self.gpu_server.stop()
        super().tearDown()

    def build_elf(self, name, extra_sym):
        yaml_path = self.getBuildArtifact(f"{name}.yaml")
        obj_path = self.getBuildArtifact(name)
        with open(yaml_path, "w") as f:
            f.write(ELF_TEMPLATE.format(extra_sym=extra_sym))
        self.yaml2obj(yaml_path, obj_path)
        with open(obj_path, "rb") as f:
            return obj_path, f.read()

    def add_memory_elf(self, name, address, extra_sym):
        _, data = self.build_elf(name, extra_sym)
        self.cpu_responder.add_memory_image(address, data)
        return len(data)

    def load_entry(
        self,
        pathname,
        load_address=None,
        memory_address=None,
        memory_size=None,
        loaded_sections=None,
    ):
        entry = {
            "pathname": pathname,
            "load": True,
            "loaded_sections": loaded_sections or [],
        }
        if load_address is not None:
            entry["load_address"] = load_address
        if memory_address is not None:
            entry["native_memory_address"] = memory_address
            entry["native_memory_size"] = memory_size
        return entry

    def unload_entry(self, pathname):
        return {"pathname": pathname, "load": False, "loaded_sections": []}

    def apply_dyld_reply(self, library_infos):
        self.gpu_responder.queue_dyld_stop(library_infos)
        self.assertSuccess(self.gpu_process.Continue())

    def connect_cpu_and_gpu(self):
        self.cpu_target = self.createTarget("a.yaml")
        self.cpu_process = self.connect(self.cpu_target)
        self.assertEqual(self.dbg.GetNumTargets(), 2, "CPU and GPU targets")
        self.gpu_target = self.dbg.GetTargetAtIndex(1)
        self.gpu_process = self.gpu_target.GetProcess()
        self.assertTrue(self.gpu_process.IsValid(), "GPU process is valid")

    def bp_packets(self):
        return [
            p
            for p in self.gpu_responder.packetLog.get_received()
            if p.startswith(("Z0,", "z0,"))
        ]

    def modules_in_memory(self):
        self.runCmd("statistics dump --all-targets")
        stats = json.loads(self.res.GetOutput())
        return [m["path"] for m in stats["modules"]]

    def image_reads(self, address, size):
        reads = []
        for packet in self.cpu_responder.packetLog.get_received():
            match = re.match("[mx]([0-9a-f]+),", packet)
            if match and address <= int(match.group(1), 16) < address + size:
                reads.append(packet)
        return reads

    def listen_for_module_events(self):
        listener = lldb.SBListener("module-events")
        self.gpu_target.GetBroadcaster().AddListener(
            listener,
            lldb.SBTarget.eBroadcastBitModulesLoaded
            | lldb.SBTarget.eBroadcastBitModulesUnloaded,
        )
        return listener

    def module_events(self, listener):
        events = []
        event = lldb.SBEvent()
        while listener.GetNextEvent(event):
            events.append(
                (event.GetType(), lldb.SBTarget.GetNumModulesFromEvent(event))
            )
        return events

    def test_in_memory_unload_and_reload_same_address(self):
        """Reloading a different in-memory image under the same name and load
        address creates a new Module and re-plants Z0."""
        v1_size = self.add_memory_elf("mem_v1.elf", 0x500000, "extra_v1")
        v2_size = self.add_memory_elf("mem_v2.elf", 0x600000, "extra_v2")

        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        self.assertEqual(bp.GetNumLocations(), 0)

        self.apply_dyld_reply(
            [self.load_entry("kernel.elf", 0x10000, 0x500000, v1_size)]
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertTrue(
            self.gpu_target.FindModule(lldb.SBFileSpec("kernel.elf")).IsValid()
        )
        self.assertEqual(self.gpu_target.FindSymbols("extra_v1").GetSize(), 1)
        self.assertTrue(
            self.gpu_target.ResolveLoadAddress(0x10000).GetSection().IsValid()
        )
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetNumResolvedLocations(), 1)
        self.assertTrue(
            any(p.startswith("Z0,10000,") for p in self.bp_packets()),
            f"expected Z0 at 0x10000, got {self.bp_packets()}",
        )

        self.apply_dyld_reply([self.unload_entry("kernel.elf")])
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertFalse(
            self.gpu_target.FindModule(lldb.SBFileSpec("kernel.elf")).IsValid()
        )
        self.assertFalse(
            self.gpu_target.ResolveLoadAddress(0x10000).GetSection().IsValid()
        )
        self.assertEqual(bp.GetNumLocations(), 0)
        self.assertEqual(bp.GetNumResolvedLocations(), 0)
        self.assertNotIn("kernel.elf", self.modules_in_memory())

        self.apply_dyld_reply(
            [self.load_entry("kernel.elf", 0x10000, 0x600000, v2_size)]
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertEqual(self.gpu_target.FindSymbols("extra_v2").GetSize(), 1)
        self.assertEqual(self.gpu_target.FindSymbols("extra_v1").GetSize(), 0)
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetNumResolvedLocations(), 1)

        addr_pkts = [
            p.split(",")[0]
            for p in self.bp_packets()
            if p.startswith(("Z0,10000,", "z0,10000,"))
        ]
        self.assertEqual(addr_pkts, ["Z0", "z0", "Z0"])

    def test_same_reply_load_then_unload(self):
        """A load followed by an unload of the same library in one reply leaves
        it absent and emits load then unload events."""
        elf_size = self.add_memory_elf("ephemeral.elf", 0x500000, "extra_eph")

        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        listener = self.listen_for_module_events()

        self.apply_dyld_reply(
            [
                self.load_entry("ephemeral.elf", 0x30000, 0x500000, elf_size),
                self.unload_entry("ephemeral.elf"),
            ]
        )

        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertFalse(
            self.gpu_target.ResolveLoadAddress(0x30000).GetSection().IsValid()
        )
        self.assertEqual(bp.GetNumLocations(), 0)
        self.assertEqual(bp.GetNumResolvedLocations(), 0)
        self.assertEqual(
            self.module_events(listener),
            [
                (lldb.SBTarget.eBroadcastBitModulesLoaded, 1),
                (lldb.SBTarget.eBroadcastBitModulesUnloaded, 1),
            ],
        )

    def test_file_backed_unload_and_reload_preserves_breakpoint_location(self):
        """File-backed modules stay in the shared cache, so breakpoint location
        IDs and options survive unload/reload."""
        obj_path, _ = self.build_elf("file_mod.elf", "extra_file")

        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        listener = self.listen_for_module_events()

        self.apply_dyld_reply([self.load_entry(obj_path, 0x40000)])
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertEqual(
            self.module_events(listener),
            [(lldb.SBTarget.eBroadcastBitModulesLoaded, 1)],
        )
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetNumResolvedLocations(), 1)
        loc = bp.GetLocationAtIndex(0)
        loc_id = loc.GetID()
        loc.SetIgnoreCount(3)

        self.apply_dyld_reply([self.unload_entry(obj_path)])
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertFalse(
            self.gpu_target.ResolveLoadAddress(0x40000).GetSection().IsValid()
        )
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetNumResolvedLocations(), 0)

        self.apply_dyld_reply([self.load_entry(obj_path, 0x50000)])
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetNumResolvedLocations(), 1)
        reloaded_loc = bp.GetLocationAtIndex(0)
        self.assertEqual(reloaded_loc.GetID(), loc_id)
        self.assertEqual(reloaded_loc.GetIgnoreCount(), 3)

        addr_pkts = [
            (p.split(",")[0], p.split(",")[1])
            for p in self.bp_packets()
            if p.startswith(("Z0,", "z0,"))
        ]
        self.assertEqual(addr_pkts, [("Z0", "40000"), ("z0", "40000"), ("Z0", "50000")])

    def test_nested_loaded_sections_unload(self):
        """Child sections loaded via loaded_sections (by path or leaf name) are
        cleared on unload."""
        elf_size = self.add_memory_elf("nested.elf", 0x500000, "extra_nested")

        self.connect_cpu_and_gpu()
        for idx, names in enumerate((["PT_LOAD[0]", ".text"], [".text"])):
            load_addr = 0x60000 + idx * 0x1000
            pathname = f"nested_{idx}.elf"
            self.apply_dyld_reply(
                [
                    self.load_entry(
                        pathname,
                        memory_address=0x500000,
                        memory_size=elf_size,
                        loaded_sections=[{"names": names, "load_address": load_addr}],
                    )
                ]
            )
            resolved = self.gpu_target.ResolveLoadAddress(load_addr)
            self.assertTrue(resolved.GetSection().IsValid())
            self.assertEqual(resolved.GetSection().GetName(), ".text")

            self.apply_dyld_reply([self.unload_entry(pathname)])
            self.assertEqual(self.gpu_target.GetNumModules(), 0)
            self.assertFalse(
                self.gpu_target.ResolveLoadAddress(load_addr).GetSection().IsValid()
            )

    def test_batched_multi_unload_and_load(self):
        """Consecutive unloads and loads in one reply are batched per run and
        applied in order when addresses are reused."""
        images = {}
        for idx, name in enumerate(("m1", "m2", "m3", "r1", "r2")):
            addr = 0x500000 + idx * 0x10000
            images[name] = (
                addr,
                self.add_memory_elf(f"{name}.elf", addr, f"extra_{name}"),
            )

        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")

        def mem_load(name, load_addr):
            mem_addr, mem_size = images[name]
            return self.load_entry(f"{name}.elf", load_addr, mem_addr, mem_size)

        self.apply_dyld_reply(
            [
                mem_load("m1", 0x10000),
                mem_load("m2", 0x20000),
                mem_load("m3", 0x30000),
            ]
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 3)
        self.assertEqual(bp.GetNumLocations(), 3)
        self.assertEqual(bp.GetNumResolvedLocations(), 3)

        listener = self.listen_for_module_events()
        self.apply_dyld_reply(
            [
                self.unload_entry("m1.elf"),
                self.unload_entry("m2.elf"),
                self.unload_entry("m3.elf"),
                mem_load("r1", 0x10000),
                mem_load("r2", 0x20000),
            ]
        )

        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        self.assertEqual(
            self.gpu_target.ResolveLoadAddress(0x10000)
            .GetModule()
            .GetFileSpec()
            .GetFilename(),
            "r1.elf",
        )
        self.assertEqual(
            self.gpu_target.ResolveLoadAddress(0x20000)
            .GetModule()
            .GetFileSpec()
            .GetFilename(),
            "r2.elf",
        )
        self.assertFalse(
            self.gpu_target.ResolveLoadAddress(0x30000).GetSection().IsValid()
        )
        self.assertEqual(bp.GetNumLocations(), 2)
        self.assertEqual(bp.GetNumResolvedLocations(), 2)
        self.assertEqual(
            self.module_events(listener),
            [
                (lldb.SBTarget.eBroadcastBitModulesUnloaded, 3),
                (lldb.SBTarget.eBroadcastBitModulesLoaded, 2),
            ],
        )

        pkts = [p.split(",")[0] for p in self.bp_packets()]
        self.assertEqual(pkts, ["Z0", "Z0", "Z0", "z0", "z0", "z0", "Z0", "Z0"])

    def test_sections_loaded_in_two_replies(self):
        """Loading an additional section of an already-loaded module resolves
        its breakpoints without re-reading the image from CPU memory."""
        elf_size = self.add_memory_elf("lazy.elf", 0x500000, "extra_lazy")

        # Disable the memory cache so a redundant ReadMemory shows up in the
        # CPU packet log.
        self.runCmd("settings set target.process.disable-memory-cache true")
        self.addTearDownHook(
            lambda: self.runCmd("settings clear target.process.disable-memory-cache")
        )

        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("second_fn")

        self.apply_dyld_reply(
            [
                self.load_entry(
                    "lazy.elf",
                    memory_address=0x500000,
                    memory_size=elf_size,
                    loaded_sections=[{"names": [".text"], "load_address": 0x60000}],
                )
            ]
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetNumResolvedLocations(), 0)
        self.assertEqual(self.bp_packets(), [])
        image_reads = self.image_reads(0x500000, elf_size)
        self.assertNotEqual(image_reads, [])

        # Put the unchanged section last to make sure `changed` is not reset.
        self.apply_dyld_reply(
            [
                self.load_entry(
                    "lazy.elf",
                    memory_address=0x500000,
                    memory_size=elf_size,
                    loaded_sections=[
                        {"names": [".text.second"], "load_address": 0x70000},
                        {"names": [".text"], "load_address": 0x60000},
                    ],
                )
            ]
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetNumResolvedLocations(), 1)
        self.assertEqual(
            [p.split(",")[:2] for p in self.bp_packets()], [["Z0", "70000"]]
        )
        self.assertEqual(self.image_reads(0x500000, elf_size), image_reads)

    def test_module_with_no_section_found_is_announced(self):
        """A module whose named section is missing is still announced once and
        logged without crashing."""
        elf_size = self.add_memory_elf("pending.elf", 0x500000, "extra_pending")

        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        listener = self.listen_for_module_events()
        # Enable dyld logging so the missing-section log path executes.
        log_path = self.getBuildArtifact("dyld.log")
        self.runCmd(f"log enable -f '{log_path}' lldb dyld")
        self.addTearDownHook(lambda: self.runCmd("log disable lldb dyld"))

        self.apply_dyld_reply(
            [
                self.load_entry(
                    "pending.elf",
                    memory_address=0x500000,
                    memory_size=elf_size,
                    loaded_sections=[
                        {"names": ["no_such_section"], "load_address": 0x80000}
                    ],
                )
            ]
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertEqual(
            self.module_events(listener),
            [(lldb.SBTarget.eBroadcastBitModulesLoaded, 1)],
        )
        self.assertEqual(bp.GetNumLocations(), 1)
        self.assertEqual(bp.GetNumResolvedLocations(), 0)

        self.runCmd("log disable lldb dyld")
        with open(log_path) as f:
            self.assertIn(
                'Failed to find section "no_such_section" in module "pending.elf"',
                f.read(),
            )

    def test_entry_without_path_or_uuid_is_ignored(self):
        """Entries with no path and no UUID are ignored on load and unload."""
        keep_size = self.add_memory_elf("keep.elf", 0x500000, "extra_keep")
        unnamed_size = self.add_memory_elf("unnamed.elf", 0x600000, "extra_unnamed")

        self.connect_cpu_and_gpu()
        self.apply_dyld_reply(
            [self.load_entry("keep.elf", 0x10000, 0x500000, keep_size)]
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 1)

        for entry in (
            self.unload_entry(""),
            self.load_entry("", 0x90000, 0x600000, unnamed_size),
        ):
            self.apply_dyld_reply([entry])
            self.assertEqual(self.gpu_target.GetNumModules(), 1)
            resolved = self.gpu_target.ResolveLoadAddress(0x10000)
            self.assertTrue(resolved.GetSection().IsValid())
            self.assertEqual(
                resolved.GetModule().GetFileSpec().GetFilename(), "keep.elf"
            )
            self.assertFalse(
                self.gpu_target.ResolveLoadAddress(0x90000).GetSection().IsValid()
            )

        self.assertEqual(self.image_reads(0x600000, unnamed_size), [])

    def test_in_memory_unload_drops_expression_results(self):
        """Unloading an in-memory image destroys its Module, so expression
        results whose types it defined are dropped with it."""
        elf_size = self.add_memory_elf("types.elf", 0x500000, "extra_types")

        self.connect_cpu_and_gpu()
        self.apply_dyld_reply(
            [self.load_entry("types.elf", 0x10000, 0x500000, elf_size)]
        )
        # The result's type stays incomplete here. Completing it later needs
        # the module that defines it.
        foo = self.gpu_target.EvaluateExpression("(struct Foo *)0x1000")
        self.assertSuccess(foo.GetError())

        self.apply_dyld_reply([self.unload_entry("types.elf")])
        self.assertNotIn("types.elf", self.modules_in_memory())
        size = self.gpu_target.EvaluateExpression(f"sizeof(*{foo.GetName()})")
        self.assertIn("undeclared identifier", size.GetError().GetCString())
