"""
Test how DynamicLoaderGDBRemoteGPU applies the libraries that a GPU plug-in
reports as loaded and unloaded.

Mock GDB servers stand in for the CPU process and the GPU plug-in, so the tests
can send replies that the real plug-ins rarely or never send, such as one that
unloads a module and loads another at the same address.
"""

import json
import os
import re

import lldb
from lldbsuite.support import seven
from lldbsuite.test.decorators import skipIfRemote
from lldbsuite.test.gdbclientutils import (
    MockGDBServer,
    MockGDBServerResponder,
    escape_binary,
    hex_encode_bytes,
)
from lldbsuite.test.lldbtest import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase

LOADED = lldb.SBTarget.eBroadcastBitModulesLoaded
UNLOADED = lldb.SBTarget.eBroadcastBitModulesUnloaded

# An image with "kernel_fn" in ".text", "second_fn" in ".text.second", and DWARF
# for "struct Foo". lldb nests ".text" in the PT_LOAD segment. It does not nest
# ".text.second", whose address is past the end of the segment.
ELF_YAML = """--- !ELF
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

# A host executable whose ".hip_fatbin" section, at offset 0x1000 of the file,
# holds a clang offload bundle. A plug-in names a code object in the bundle by
# its offset and size in this file.
HOST_ELF_YAML = """--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2LSB
  Type:    ET_DYN
  Machine: EM_X86_64
Sections:
  - Name:         .hip_fatbin
    Type:         SHT_PROGBITS
    Offset:       0x1000
    AddressAlign: 0x10
    Content:      "{bundle}"
"""

# A library whose code starts at file address 0x1000, so the slide of a copy
# differs from the address of its first section.
ELF_ABOVE_ZERO_YAML = """--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2LSB
  Type:    ET_DYN
  Machine: EM_X86_64
Sections:
  - Name:         .text
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:      0x1000
    AddressAlign: 0x4
    Content:      "c3c3c3c3"
ProgramHeaders:
  - Type:     PT_LOAD
    Flags:    [ PF_X, PF_R ]
    VAddr:    0x1000
    Align:    0x10
    FirstSec: .text
    LastSec:  .text
"""


# A library with a GNU build ID (UUID) so entries can match it by UUID.
def elf_with_uuid_yaml(uuid_hex, extra_section=False):
    extra = ""
    if extra_section:
        extra = """  - Name:         .rodata.pad
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC ]
    Address:      0x100
    AddressAlign: 0x10
    Size:         0x400
"""
    return f"""--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2LSB
  Type:    ET_DYN
  Machine: EM_X86_64
Sections:
  - Name:         .note.gnu.build-id
    Type:         SHT_NOTE
    Flags:        [ SHF_ALLOC ]
    Address:      0x0
    AddressAlign: 0x4
    Notes:
      - Name:     GNU
        Type:     NT_GNU_BUILD_ID
        Desc:     {uuid_hex}
  - Name:         .text
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:      0x40
    AddressAlign: 0x4
    Content:      "c3c3c3c3"
{extra}ProgramHeaders:
  - Type:     PT_LOAD
    Flags:    [ PF_X, PF_R ]
    VAddr:    0x0
    Align:    0x10
    FirstSec: .note.gnu.build-id
    LastSec:  .text
Symbols:
  - Name:    kernel_fn
    Type:    STT_FUNC
    Section: .text
    Binding: STB_GLOBAL
    Value:   0x40
    Size:    0x4
"""


def loaded_section(names, load_address):
    """A loaded_sections item. `names` is the section's path from a top-level
    section, or just its own name."""
    return {"names": names, "load_address": load_address}


class CPUPluginResponder(MockGDBServerResponder):
    """The CPU process's server. It advertises a GPU plug-in, tells lldb to
    connect to the GPU server, and serves the images that GPU modules are
    read from."""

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
    """The GPU process's server. It selects DynamicLoaderGDBRemoteGPU and
    answers each library-info request with the next queued reply."""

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


@skipIfRemote
class TestDynamicLoaderGDBRemoteGPU(GDBRemoteTestBase):
    def setUp(self):
        super().setUp()
        self.gpu_server = MockGDBServer(self.server_socket_class())
        self.gpu_server.start()
        self.gpu_responder = GPUDyldResponder()
        self.gpu_server.responder = self.gpu_responder
        self.cpu_responder = CPUPluginResponder(self.gpu_server.get_connect_url())
        self.server.responder = self.cpu_responder
        self.memory_images = {}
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

    def build_elf(self, name, yaml=ELF_YAML):
        """Build the image `name` from `yaml`. Return its path and bytes."""
        yaml_path = self.getBuildArtifact(f"{name}.yaml")
        obj_path = self.getBuildArtifact(name)
        with open(yaml_path, "w") as f:
            f.write(yaml)
        self.yaml2obj(yaml_path, obj_path)
        with open(obj_path, "rb") as f:
            return obj_path, f.read()

    def add_memory_image(self, name, address, yaml=ELF_YAML):
        """Build the image `name` and serve it from CPU memory at `address`."""
        _, data = self.build_elf(name, yaml)
        self.cpu_responder.add_memory_image(address, data)
        self.memory_images[name] = (address, len(data))

    def load_entry(
        self, pathname, load_address=None, image=None, loaded_sections=None, uuid=None
    ):
        """A library-info entry that loads `pathname`, either at
        `load_address` or with `loaded_sections`. With `image`, lldb reads the
        module from that memory image instead of from the file `pathname`."""
        entry = {
            "pathname": pathname,
            "load": True,
            "loaded_sections": loaded_sections or [],
        }
        if load_address is not None:
            entry["load_address"] = load_address
        if image is not None:
            address, size = self.memory_images[image]
            entry["native_memory_address"] = address
            entry["native_memory_size"] = size
        if uuid is not None:
            entry["uuid"] = uuid
        return entry

    def unload_entry(self, pathname, load_address=None, uuid=None):
        """A library-info entry that unloads `pathname`, or with
        `load_address`, only the copy of it loaded there."""
        entry = {"pathname": pathname, "load": False, "loaded_sections": []}
        if load_address is not None:
            entry["load_address"] = load_address
        if uuid is not None:
            entry["uuid"] = uuid
        return entry

    def connect_cpu_and_gpu(self):
        self.cpu_target = self.createTarget("a.yaml")
        self.cpu_process = self.connect(self.cpu_target)
        self.assertEqual(self.dbg.GetNumTargets(), 2, "CPU and GPU targets")
        self.gpu_target = self.dbg.GetTargetAtIndex(1)
        self.gpu_process = self.gpu_target.GetProcess()
        self.assertTrue(self.gpu_process.IsValid(), "GPU process is valid")

    def dyld_stop(self, *entries):
        """Stop the GPU process for its dynamic loader and answer the
        library-info request with `entries`. Return once lldb has applied
        them."""
        self.gpu_responder.queue_dyld_stop(list(entries))
        self.assertSuccess(self.gpu_process.Continue())

    def module_at(self, load_address):
        """The module with a section loaded at `load_address`."""
        resolved = self.gpu_target.ResolveLoadAddress(load_address)
        self.assertTrue(
            resolved.GetSection().IsValid(), f"nothing at {load_address:#x}"
        )
        return resolved.GetModule()

    def assertModuleAt(self, load_address, filename):
        self.assertEqual(
            self.module_at(load_address).GetFileSpec().GetFilename(), filename
        )

    def assertNothingAt(self, load_address):
        resolved = self.gpu_target.ResolveLoadAddress(load_address)
        self.assertFalse(
            resolved.GetSection().IsValid(), f"a section is at {load_address:#x}"
        )
        # A section whose module was freed is not valid either, so also check
        # that the address did not resolve. An unresolved address keeps the
        # load address as its offset.
        self.assertEqual(
            resolved.GetOffset(),
            load_address,
            f"{load_address:#x} resolves into a section of a freed module",
        )

    def assertLocations(self, bp, total, resolved):
        self.assertEqual(
            (bp.GetNumLocations(), bp.GetNumResolvedLocations()), (total, resolved)
        )

    def breakpoint_packets(self):
        """The Z0 and z0 packets the GPU server received, as (packet, address)
        pairs."""
        return [
            tuple(packet.split(",")[:2])
            for packet in self.gpu_responder.packetLog.get_received()
            if packet.startswith(("Z0,", "z0,"))
        ]

    def image_reads(self, image):
        """The CPU server's memory reads within the memory image `image`."""
        address, size = self.memory_images[image]
        reads = []
        for packet in self.cpu_responder.packetLog.get_received():
            match = re.match("[mx]([0-9a-f]+),", packet)
            if match and address <= int(match.group(1), 16) < address + size:
                reads.append(packet)
        return reads

    def listen_for_module_events(self):
        listener = lldb.SBListener("module-events")
        self.gpu_target.GetBroadcaster().AddListener(listener, LOADED | UNLOADED)
        return listener

    def module_events(self, listener):
        """The module events received so far, as (type, module count) pairs."""
        events = []
        event = lldb.SBEvent()
        while listener.GetNextEvent(event):
            events.append(
                (event.GetType(), lldb.SBTarget.GetNumModulesFromEvent(event))
            )
        return events

    def test_load_then_unload_in_one_reply(self):
        """A reply can load a library and then unload it. lldb must apply the
        entries in order, so the library ends up unloaded, and listeners get a
        load event and then an unload event."""
        self.add_memory_image("ephemeral.elf", 0x500000)
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        listener = self.listen_for_module_events()

        self.dyld_stop(
            self.load_entry("ephemeral.elf", 0x30000, image="ephemeral.elf"),
            self.unload_entry("ephemeral.elf"),
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertNothingAt(0x30000)
        self.assertLocations(bp, total=0, resolved=0)
        self.assertEqual(self.module_events(listener), [(LOADED, 1), (UNLOADED, 1)])

    def test_unload_and_load_in_one_reply_reusing_addresses(self):
        """A reply can unload modules and then load new ones at the same
        addresses. lldb must finish the unloads, which clears their breakpoint
        sites (z0), before the loads set new ones (Z0). A stale site would make
        lldb skip the Z0, and the new code would never stop. A new module can
        reuse the name of an unloaded one, as when a plug-in names in-memory
        images by their address, and lldb must make it from the new image.
        Listeners get one unload event and one load event for the reply."""
        # Only the new images have "reloaded_fn", which tells a module made
        # from one of them apart from a module made from an old image.
        new_yaml = ELF_YAML.replace("second_fn", "reloaded_fn")
        for index, name in enumerate(("old1", "old2", "old3", "new1", "new2")):
            yaml = new_yaml if name.startswith("new") else ELF_YAML
            self.add_memory_image(f"{name}.elf", 0x500000 + index * 0x10000, yaml)
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")

        def load(name, load_address):
            return self.load_entry(f"{name}.elf", load_address, image=f"{name}.elf")

        self.dyld_stop(
            load("old1", 0x10000), load("old2", 0x20000), load("old3", 0x30000)
        )
        self.assertLocations(bp, total=3, resolved=3)

        listener = self.listen_for_module_events()
        self.dyld_stop(
            self.unload_entry("old1.elf"),
            self.unload_entry("old2.elf"),
            self.unload_entry("old3.elf"),
            # The name of a module that was just unloaded, with a new image.
            self.load_entry("old1.elf", 0x10000, image="new1.elf"),
            load("new2", 0x20000),
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        self.assertModuleAt(0x10000, "old1.elf")
        self.assertModuleAt(0x20000, "new2.elf")
        self.assertNothingAt(0x30000)
        reloaded = self.gpu_target.ResolveLoadAddress(0x10000).GetModule()
        self.assertTrue(
            reloaded.FindSymbol("reloaded_fn").IsValid(),
            "the module that reuses the name old1.elf is made from the new image",
        )
        self.assertLocations(bp, total=2, resolved=2)
        self.assertEqual(self.module_events(listener), [(UNLOADED, 3), (LOADED, 2)])
        self.assertEqual(
            [packet for packet, _ in self.breakpoint_packets()],
            ["Z0", "Z0", "Z0", "z0", "z0", "z0", "Z0", "Z0"],
        )

    def test_reload_file_backed_module_keeps_breakpoint_location(self):
        """Loading a module read from a file again must bring back the same
        module, even after lldb frees the modules that only the shared module
        cache holds. Its breakpoint location must keep its ID and ignore
        count, and move to the new load address."""
        obj_path, _ = self.build_elf("file_mod.elf")
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        listener = self.listen_for_module_events()

        self.dyld_stop(self.load_entry(obj_path, 0x40000))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertEqual(self.module_events(listener), [(LOADED, 1)])
        self.assertLocations(bp, total=1, resolved=1)
        location = bp.GetLocationAtIndex(0)
        location_id = location.GetID()
        location.SetIgnoreCount(3)

        self.dyld_stop(self.unload_entry(obj_path))
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertNothingAt(0x40000)
        self.assertLocations(bp, total=1, resolved=0)
        # Take the unload event off the listener's queue. It holds the module.
        self.assertEqual(self.module_events(listener), [(UNLOADED, 1)])

        lldb.SBDebugger.MemoryPressureDetected()
        self.dyld_stop(self.load_entry(obj_path, 0x50000))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertLocations(bp, total=1, resolved=1)
        location = bp.GetLocationAtIndex(0)
        self.assertEqual(location.GetID(), location_id)
        self.assertEqual(location.GetIgnoreCount(), 3)
        self.assertEqual(
            self.breakpoint_packets(),
            [("Z0", "40000"), ("z0", "40000"), ("Z0", "50000")],
        )

    def test_load_reads_a_changed_file_again(self):
        """The file of a library can change between its unload and its next
        load. The load must read the file again instead of taking back the
        module of the old file. No load takes that module back, so a breakpoint
        must keep no location in it. A value that a script kept must still read
        its type from it."""
        obj_path, _ = self.build_elf("changing.elf")
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        self.dyld_stop(self.load_entry(obj_path, 0x40000))
        foo = self.gpu_target.EvaluateExpression("(struct Foo *)0x1000")
        self.assertSuccess(foo.GetError())
        self.dyld_stop(self.unload_entry(obj_path, 0x40000))

        # Replace the file rather than write over it, because lldb can map the
        # old one. lldb compares modification times, so make them differ.
        new_path, _ = self.build_elf(
            "changed.elf", ELF_YAML.replace("second_fn", "reloaded_fn")
        )
        os.replace(new_path, obj_path)
        mtime = os.stat(obj_path).st_mtime_ns + 10**9
        os.utime(obj_path, ns=(mtime, mtime))
        self.dyld_stop(self.load_entry(obj_path, 0x40000))
        self.assertTrue(self.module_at(0x40000).FindSymbol("reloaded_fn").IsValid())
        self.assertLocations(bp, total=1, resolved=1)
        self.assertEqual(foo.GetType().GetPointeeType().GetByteSize(), 4)

    def test_section_loaded_by_later_reply(self):
        """A later reply can load one more section of a module that is already
        loaded. lldb must reuse the module without reading its image again. It
        must resolve the breakpoint in the new section even when a section that
        did not move comes last in the reply.

        ".text" is nested in the PT_LOAD segment, and the first reply names it
        by its path from there. Unloading the module must unload that section
        too, or its address keeps resolving into the unloaded module."""
        self.add_memory_image("lazy.elf", 0x500000)
        # Disable the memory cache so that reading the image again reaches the
        # CPU server and shows up in its packet log.
        self.runCmd("settings set target.process.disable-memory-cache true")
        self.addTearDownHook(
            lambda: self.runCmd("settings clear target.process.disable-memory-cache")
        )
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("second_fn")

        self.dyld_stop(
            self.load_entry(
                "lazy.elf",
                image="lazy.elf",
                loaded_sections=[loaded_section(["PT_LOAD[0]", ".text"], 0x60000)],
            )
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertLocations(bp, total=1, resolved=0)
        self.assertEqual(self.breakpoint_packets(), [])
        reads = self.image_reads("lazy.elf")
        self.assertNotEqual(reads, [])

        self.dyld_stop(
            self.load_entry(
                "lazy.elf",
                image="lazy.elf",
                loaded_sections=[
                    loaded_section([".text.second"], 0x70000),
                    loaded_section([".text"], 0x60000),
                ],
            )
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertLocations(bp, total=1, resolved=1)
        self.assertEqual(self.breakpoint_packets(), [("Z0", "70000")])
        self.assertEqual(self.image_reads("lazy.elf"), reads)

        self.dyld_stop(self.unload_entry("lazy.elf"))
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertNothingAt(0x60000)
        self.assertNothingAt(0x70000)

    def test_module_with_missing_section_is_announced(self):
        """A plug-in can name a section that the module does not have. lldb
        must still add the module and announce it once, and must log the
        missing section without crashing."""
        self.add_memory_image("pending.elf", 0x500000)
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        listener = self.listen_for_module_events()
        # The missing section is reported only in this log.
        log_path = self.getBuildArtifact("dyld.log")
        self.runCmd(f"log enable -f '{log_path}' lldb dyld")
        self.addTearDownHook(lambda: self.runCmd("log disable lldb dyld"))

        self.dyld_stop(
            self.load_entry(
                "pending.elf",
                image="pending.elf",
                loaded_sections=[loaded_section(["no_such_section"], 0x80000)],
            )
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertEqual(self.module_events(listener), [(LOADED, 1)])
        self.assertLocations(bp, total=1, resolved=0)

        self.runCmd("log disable lldb dyld")
        with open(log_path) as f:
            self.assertIn(
                'Failed to find section "no_such_section" in module "pending.elf"',
                f.read(),
            )

    def test_entries_without_path_or_uuid_are_ignored(self):
        """An entry with no path and no UUID would match every module in the
        target. lldb must ignore it, whether it loads or unloads."""
        self.add_memory_image("keep.elf", 0x500000)
        self.add_memory_image("unnamed.elf", 0x600000)
        self.connect_cpu_and_gpu()
        self.dyld_stop(self.load_entry("keep.elf", 0x10000, image="keep.elf"))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)

        for entry in (
            self.unload_entry(""),
            self.load_entry("", 0x90000, image="unnamed.elf"),
        ):
            self.dyld_stop(entry)
            self.assertEqual(self.gpu_target.GetNumModules(), 1)
            self.assertModuleAt(0x10000, "keep.elf")
            self.assertNothingAt(0x90000)

        self.assertEqual(self.image_reads("unnamed.elf"), [])

    def check_expression_result_outlives_unload(self, pathname, image):
        self.connect_cpu_and_gpu()
        self.dyld_stop(self.load_entry(pathname, 0x10000, image=image))
        # The result's type stays incomplete here. Completing it later needs
        # the module that defines it.
        foo = self.gpu_target.EvaluateExpression("(struct Foo *)0x1000")
        self.assertSuccess(foo.GetError())

        self.dyld_stop(self.unload_entry(pathname))
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        lldb.SBDebugger.MemoryPressureDetected()
        # A value that a script kept still reads its type from the module.
        self.assertEqual(foo.GetType().GetPointeeType().GetByteSize(), 4)
        size = self.gpu_target.EvaluateExpression(f"sizeof(*{foo.GetName()})")
        self.assertSuccess(size.GetError())
        self.assertEqual(size.GetValueAsUnsigned(), 4)

    def test_expression_result_outlives_unloaded_in_memory_module(self):
        """An expression result can use a type from an in-memory module, and
        lldb completes the type from that module later. Nothing else holds an
        in-memory module, so lldb must keep it allocated after the unload."""
        self.add_memory_image("types.elf", 0x500000)
        self.check_expression_result_outlives_unload("types.elf", "types.elf")

    def test_expression_result_outlives_unloaded_file_backed_module(self):
        """After the unload, only the shared module cache holds a module read
        from a file. lldb must keep it allocated when it frees the modules
        that only the cache holds."""
        obj_path, _ = self.build_elf("file_types.elf")
        self.check_expression_result_outlives_unload(obj_path, None)

    def test_clear_load_address_keeps_expression_results(self):
        """Clearing a module's load addresses while it stays in the target
        must not flush persistent expression results, even for an in-memory
        module that is not in the shared module cache."""
        self.add_memory_image("keep.elf", 0x500000)
        self.connect_cpu_and_gpu()
        self.dyld_stop(self.load_entry("keep.elf", 0x10000, image="keep.elf"))
        result = self.gpu_target.EvaluateExpression("1 + 1")
        self.assertSuccess(result.GetError())

        module = self.gpu_target.GetModuleAtIndex(0)
        self.assertSuccess(self.gpu_target.ClearModuleLoadAddress(module))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        again = self.gpu_target.EvaluateExpression(f"{result.GetName()} + 1")
        self.assertSuccess(again.GetError())
        self.assertEqual(again.GetValueAsUnsigned(), 3)

    def test_reloading_a_memory_image_makes_a_new_module(self):
        """A program can load and unload one image many times, and a plug-in
        can give each load another name. Each load must get a new module made
        from the image, while lldb keeps the unloaded one for the results that
        use it. A breakpoint resolves in each new module."""
        self.add_memory_image("jit.elf", 0x500000)
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        self.dyld_stop(self.load_entry("jit.elf", 0x10000, image="jit.elf"))
        first = self.gpu_target.GetModuleAtIndex(0)
        foo = self.gpu_target.EvaluateExpression("(struct Foo *)0x1000")
        self.assertSuccess(foo.GetError())
        self.dyld_stop(self.unload_entry("jit.elf"))
        self.assertEqual(self.gpu_target.GetNumModules(), 0)

        # The same bytes under another name and at another address.
        self.memory_images["jit-2.elf"] = self.memory_images["jit.elf"]
        self.dyld_stop(self.load_entry("jit-2.elf", 0x20000, image="jit-2.elf"))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertNotEqual(self.gpu_target.GetModuleAtIndex(0), first)
        self.assertModuleAt(0x20000, "jit-2.elf")
        self.assertNothingAt(0x10000)
        self.assertLocations(bp, total=1, resolved=1)
        self.assertEqual(
            self.breakpoint_packets(),
            [("Z0", "10000"), ("z0", "10000"), ("Z0", "20000")],
        )
        # Drop the test's own reference. The result must still find its type.
        del first
        lldb.SBDebugger.MemoryPressureDetected()
        size = self.gpu_target.EvaluateExpression(f"sizeof(*{foo.GetName()})")
        self.assertSuccess(size.GetError())
        self.assertEqual(size.GetValueAsUnsigned(), 4)

    def test_same_memory_image_loaded_twice(self):
        """A program can load one image twice at once, and a plug-in can name
        the two loads differently. lldb must make a module for each load, and
        an unload must remove only the one it names."""
        self.add_memory_image("dup.elf", 0x500000)
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")

        self.dyld_stop(
            self.load_entry("dup-1.elf", 0x10000, image="dup.elf"),
            self.load_entry("dup-2.elf", 0x20000, image="dup.elf"),
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        self.assertLocations(bp, total=2, resolved=2)

        self.dyld_stop(self.unload_entry("dup-1.elf"))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertNothingAt(0x10000)
        self.assertModuleAt(0x20000, "dup-2.elf")
        self.assertLocations(bp, total=1, resolved=1)

    def test_failed_memory_read_does_not_fall_back_to_disk(self):
        """If a load entry names an in-memory image that cannot be read from
        the CPU process, lldb must skip it instead of falling back to loading
        a file on disk with the same pathname."""
        obj_path, data = self.build_elf("disk_fallback.elf")
        self.connect_cpu_and_gpu()

        self.memory_images["unreadable.elf"] = (0x900000, len(data))
        entry = self.load_entry(obj_path, 0x10000, image="unreadable.elf")
        self.dyld_stop(entry)
        self.assertNotEqual(self.image_reads("unreadable.elf"), [])
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertNothingAt(0x10000)

    def test_file_loaded_by_two_gpus(self):
        """Each GPU can load its own copy of one file, at its own addresses.
        lldb must make a module for each copy, so that a breakpoint gets a
        location and a breakpoint site in each. An unload with a load address
        must remove only the copy loaded there. The next load, even at other
        addresses, must take back the unloaded module with its breakpoint
        location. A load of one more copy must make another module."""
        obj_path, _ = self.build_elf("shared.elf")
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")

        self.dyld_stop(self.load_entry(obj_path, 0x40000))
        self.dyld_stop(self.load_entry(obj_path, 0x50000))
        # A load at the addresses of a copy reuses its module.
        self.dyld_stop(self.load_entry(obj_path, 0x50000))
        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        first = self.module_at(0x40000)
        second = self.module_at(0x50000)
        self.assertNotEqual(first, second)
        self.assertLocations(bp, total=2, resolved=2)

        # The unload must look past the copy that the target lists first.
        self.dyld_stop(self.unload_entry(obj_path, 0x50000))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertNothingAt(0x50000)
        self.assertEqual(self.module_at(0x40000), first)
        self.assertLocations(bp, total=2, resolved=1)

        self.dyld_stop(self.load_entry(obj_path, 0x60000))
        self.assertEqual(self.module_at(0x60000), second)
        self.assertLocations(bp, total=2, resolved=2)

        self.dyld_stop(self.load_entry(obj_path, 0x50000))
        self.assertEqual(self.gpu_target.GetNumModules(), 3)
        self.assertEqual(self.module_at(0x60000), second)
        self.assertNotIn(self.module_at(0x50000), (first, second))
        self.assertLocations(bp, total=3, resolved=3)
        self.assertEqual(
            self.breakpoint_packets(),
            [
                ("Z0", "40000"),
                ("Z0", "50000"),
                ("z0", "50000"),
                ("Z0", "60000"),
                ("Z0", "50000"),
            ],
        )

    def test_file_copies_unloaded_in_one_reply_come_back(self):
        """A plug-in can unload every copy of a file in one reply, in the order
        that it loaded them, and load them again in another order. Each load
        must take back the module unloaded from its addresses, even after lldb
        frees the modules that only the shared module cache holds. The
        breakpoint locations must keep their IDs and conditions."""
        obj_path, _ = self.build_elf("shared.elf")
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        addresses = [0x40000, 0x50000]

        self.dyld_stop(*[self.load_entry(obj_path, address) for address in addresses])
        self.assertLocations(bp, total=2, resolved=2)
        # Name the copy of each location in its condition.
        for location in bp:
            location.SetCondition(f"copy == {location.GetLoadAddress():#x}")
        location_ids = [location.GetID() for location in bp]

        self.dyld_stop(*[self.unload_entry(obj_path, address) for address in addresses])
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertLocations(bp, total=2, resolved=0)

        lldb.SBDebugger.MemoryPressureDetected()
        self.dyld_stop(
            *[self.load_entry(obj_path, address) for address in reversed(addresses)]
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        self.assertLocations(bp, total=2, resolved=2)
        self.assertEqual([location.GetID() for location in bp], location_ids)
        for location in bp:
            self.assertEqual(
                location.GetCondition(), f"copy == {location.GetLoadAddress():#x}"
            )

    def test_memory_image_loaded_by_two_gpus_in_one_reply(self):
        """One reply can load a copy of an in-memory image for each GPU, under
        one name. lldb must make a module for each copy. An unload without a
        load address must remove every copy."""
        self.add_memory_image("kernels.elf", 0x500000)
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")

        self.dyld_stop(
            self.load_entry("kernels.elf", 0x10000, image="kernels.elf"),
            self.load_entry("kernels.elf", 0x20000, image="kernels.elf"),
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        self.assertModuleAt(0x10000, "kernels.elf")
        self.assertModuleAt(0x20000, "kernels.elf")
        self.assertLocations(bp, total=2, resolved=2)

        self.dyld_stop(self.unload_entry("kernels.elf"))
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertNothingAt(0x10000)
        self.assertNothingAt(0x20000)
        self.assertLocations(bp, total=0, resolved=0)

    def test_file_slice_loaded_by_two_gpus(self):
        """A plug-in can name a code object by its slice of a file, such as an
        entry of the offload bundle in a host executable. Each GPU's copy of the
        slice must get a module of its own, as a whole file does, and an unload
        with a load address must remove only that copy."""
        _, image = self.build_elf("kernel.elf")
        # A clang offload bundle with one entry. Its header holds the magic, the
        # number of entries, and the entry's offset in the bundle, size, ID size
        # and ID. The image follows at offset 0x100 of the bundle.
        entry_id = b"hipv4-x86_64-unknown-linux-gnu"
        fields = (1, 0x100, len(image), len(entry_id))
        header = b"__CLANG_OFFLOAD_BUNDLE__"
        header += b"".join(field.to_bytes(8, "little") for field in fields)
        bundle = (header + entry_id).ljust(0x100, b"\0") + image
        host_path, _ = self.build_elf(
            "host.elf", HOST_ELF_YAML.format(bundle=bundle.hex())
        )
        # The bundle starts at offset 0x1000 of the host file.
        file_slice = {"file_offset": 0x1100, "file_size": len(image)}
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")

        self.dyld_stop(
            dict(self.load_entry(host_path, 0x40000), **file_slice),
            dict(self.load_entry(host_path, 0x50000), **file_slice),
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        self.assertModuleAt(0x40000, "host.elf")
        self.assertModuleAt(0x50000, "host.elf")
        self.assertLocations(bp, total=2, resolved=2)

        self.dyld_stop(dict(self.unload_entry(host_path, 0x40000), **file_slice))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertNothingAt(0x40000)
        self.assertModuleAt(0x50000, "host.elf")
        self.assertLocations(bp, total=2, resolved=1)

    def test_copies_are_named_by_slide(self):
        """The load address of a copy is the slide of its sections, not the
        address of its first section. lldb must name copies by the slide when
        the sections of the file start above address 0."""
        obj_path, _ = self.build_elf("above_zero.elf", ELF_ABOVE_ZERO_YAML)
        self.connect_cpu_and_gpu()

        self.dyld_stop(
            self.load_entry(obj_path, 0x40000), self.load_entry(obj_path, 0x50000)
        )
        # A load at the slide of a copy reuses its module.
        self.dyld_stop(self.load_entry(obj_path, 0x50000))
        self.assertEqual(self.gpu_target.GetNumModules(), 2)

        self.dyld_stop(self.unload_entry(obj_path, 0x50000))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertModuleAt(0x41000, "above_zero.elf")
        self.assertNothingAt(0x51000)

    def test_load_reuses_copy_with_cleared_load_address(self):
        """A client can clear the load addresses of a copy, which leaves its
        module in the target. A load at the address of another copy must find
        that copy, even when the target lists the cleared copy first. A load at
        other addresses must reuse the cleared module rather than make one
        more."""
        obj_path, _ = self.build_elf("shared.elf")
        self.connect_cpu_and_gpu()
        # The target lists the copy at 0x50000 first.
        self.dyld_stop(
            self.load_entry(obj_path, 0x50000), self.load_entry(obj_path, 0x40000)
        )
        cleared = self.module_at(0x50000)
        loaded = self.module_at(0x40000)
        self.assertSuccess(self.gpu_target.ClearModuleLoadAddress(cleared))

        self.dyld_stop(self.load_entry(obj_path, 0x40000))
        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        self.assertEqual(self.module_at(0x40000), loaded)

        self.dyld_stop(self.load_entry(obj_path, 0x60000))
        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        self.assertEqual(self.module_at(0x60000), cleared)

    def test_unload_leaves_copy_with_cleared_load_address(self):
        """A client can clear the load addresses of a copy, which leaves its
        module in the target. An unload at the address of another copy must
        remove only that copy, even when the target lists the cleared copy
        first. An unload at an address where no copy is loaded removes the
        cleared copy."""
        obj_path, _ = self.build_elf("shared.elf")
        self.connect_cpu_and_gpu()
        # The target lists the copy at 0x50000 first.
        self.dyld_stop(
            self.load_entry(obj_path, 0x50000), self.load_entry(obj_path, 0x40000)
        )
        cleared = self.module_at(0x50000)
        self.assertSuccess(self.gpu_target.ClearModuleLoadAddress(cleared))

        self.dyld_stop(self.unload_entry(obj_path, 0x40000))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertEqual(self.gpu_target.GetModuleAtIndex(0), cleared)

        self.dyld_stop(self.unload_entry(obj_path, 0x50000))
        self.assertEqual(self.gpu_target.GetNumModules(), 0)

    def test_unload_elsewhere_leaves_module_with_nested_section_loaded(self):
        """A plug-in can load a section nested in a segment without loading
        the segment. An unload at an address where no copy is loaded removes
        only a copy with no section loaded, so it must leave this module
        loaded."""
        self.add_memory_image("nested.elf", 0x500000)
        self.connect_cpu_and_gpu()
        self.dyld_stop(
            self.load_entry(
                "nested.elf",
                image="nested.elf",
                loaded_sections=[loaded_section(["PT_LOAD[0]", ".text"], 0x60000)],
            )
        )
        self.dyld_stop(self.unload_entry("nested.elf", 0x90000))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)
        self.assertModuleAt(0x60000, "nested.elf")

    def test_copies_of_a_file_found_through_search_paths(self):
        """A plug-in can name a library by its file name alone, which lldb
        finds through target.exec-search-paths. Each copy must be made from the
        file that lldb found."""
        obj_path, _ = self.build_elf("search_path_only.elf")
        # Targets copy this setting when they are created.
        self.runCmd(
            f"settings set target.exec-search-paths '{os.path.dirname(obj_path)}'"
        )
        self.addTearDownHook(
            lambda: self.runCmd("settings clear target.exec-search-paths")
        )
        self.connect_cpu_and_gpu()

        self.dyld_stop(
            self.load_entry("search_path_only.elf", 0x40000),
            self.load_entry("search_path_only.elf", 0x50000),
        )
        self.assertEqual(self.gpu_target.GetNumModules(), 2)
        self.assertEqual(self.module_at(0x40000).GetFileSpec().fullpath, obj_path)
        self.assertEqual(self.module_at(0x50000).GetFileSpec().fullpath, obj_path)

    def test_unload_retires_module_whose_file_changed_before_unload(self):
        """If a library's file changed on disk before it is unloaded, no later
        load can reuse the old module. Unloading must delete its breakpoint
        locations immediately while keeping the module allocated for types
        that still point into it."""
        obj_path, _ = self.build_elf("changed_before_unload.elf")
        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        self.dyld_stop(self.load_entry(obj_path, 0x40000))
        foo_type = self.gpu_target.FindFirstType("Foo")
        self.assertTrue(foo_type.IsValid())

        new_path, _ = self.build_elf(
            "changed_before_unload_v2.elf",
            ELF_YAML.replace("second_fn", "reloaded_fn"),
        )
        os.replace(new_path, obj_path)
        mtime = os.stat(obj_path).st_mtime_ns + 2 * 10**9
        os.utime(obj_path, ns=(mtime, mtime))

        self.dyld_stop(self.unload_entry(obj_path, 0x40000))
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertLocations(bp, total=0, resolved=0)
        lldb.SBDebugger.MemoryPressureDetected()
        self.assertEqual(foo_type.GetByteSize(), 4)

    def test_uuid_reload_at_another_path_retires_changed_unloaded_module(self):
        """When an unloaded module whose file changed on disk is matched by
        UUID from a load at a different path, lldb must retire the old module
        so its dead breakpoint location is deleted."""
        uuid_hex = "0102030405060708090a0b0c0d0e0f03"
        uuid_str = "01020304-0506-0708-090A-0B0C0D0E0F03"
        dir_a = self.getBuildArtifact("uuid_retire_a")
        dir_b = self.getBuildArtifact("uuid_retire_b")
        os.makedirs(dir_a, exist_ok=True)
        os.makedirs(dir_b, exist_ok=True)
        _, data = self.build_elf("uuid_retire_src.elf", elf_with_uuid_yaml(uuid_hex))
        path_a = os.path.join(dir_a, "lib.elf")
        path_b = os.path.join(dir_b, "lib.elf")
        with open(path_a, "wb") as f:
            f.write(data)
        with open(path_b, "wb") as f:
            f.write(data)

        self.connect_cpu_and_gpu()
        bp = self.gpu_target.BreakpointCreateByName("kernel_fn")
        self.dyld_stop(self.load_entry(path_a, 0x40000, uuid=uuid_str))
        self.assertLocations(bp, total=1, resolved=1)
        self.dyld_stop(self.unload_entry(path_a, 0x40000, uuid=uuid_str))

        mtime = os.stat(path_a).st_mtime_ns + 2 * 10**9
        os.utime(path_a, ns=(mtime, mtime))
        self.dyld_stop(self.load_entry(path_b, 0x40000, uuid=uuid_str))
        self.assertLocations(bp, total=1, resolved=1)

    def test_uuid_only_unload_removes_matching_module(self):
        """An unload entry with an empty pathname and a valid UUID must not be
        ignored and must remove the matching module."""
        uuid_hex = "0102030405060708090a0b0c0d0e0f04"
        uuid_str = "01020304-0506-0708-090A-0B0C0D0E0F04"
        obj_path, _ = self.build_elf("uuid_only.elf", elf_with_uuid_yaml(uuid_hex))
        self.connect_cpu_and_gpu()
        self.dyld_stop(self.load_entry(obj_path, 0x40000, uuid=uuid_str))
        self.assertEqual(self.gpu_target.GetNumModules(), 1)

        self.dyld_stop(self.unload_entry("", uuid=uuid_str))
        self.assertEqual(self.gpu_target.GetNumModules(), 0)
        self.assertNothingAt(0x40040)
