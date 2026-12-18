"""
Test that a frame keeps the address space that its call frame information puts
its CFA in, and that a variable at an offset from a frame base computed from the
CFA is read in that address space.
"""

import json

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase
from lldbsuite.test import lldbutil

# Frame 0 is stopped in leaf at its first instruction, a ret, so its CFA is the
# stack pointer plus 8.
LEAF_PC = 0x401000
SP = 0x7FFFF000
# The return address into f that the ret would pop.
RETURN_PC = 0x401018
# The CFA of f is its stack pointer, the CFA of leaf, plus 16, in address
# space 1.
F_CFA = SP + 8 + 16
# x is at DW_OP_fbreg -8, and the frame base of f is DW_OP_call_frame_cfa.
X_ADDRESS = F_CFA - 8

ADDRESS_SPACES = [{"name": "stack", "space_id": 1, "is_thread_specific": True}]

REGISTER_NAMES = [
    "rax",
    "rbx",
    "rcx",
    "rdx",
    "rsi",
    "rdi",
    "rbp",
    "rsp",
    "r8",
    "r9",
    "r10",
    "r11",
    "r12",
    "r13",
    "r14",
    "r15",
    "rip",
]
REGISTER_VALUES = {"rsp": SP, "rip": LEAF_PC}


def target_xml():
    registers = "".join(
        '<reg name="%s" bitsize="64" type="int64" regnum="%d"/>' % (name, regnum)
        for regnum, name in enumerate(REGISTER_NAMES)
    )
    return (
        '<?xml version="1.0"?><target><architecture>i386:x86-64</architecture>'
        '<feature name="org.gnu.gdb.i386.core">%s</feature></target>' % registers
    )


def register_hex(name):
    return REGISTER_VALUES.get(name, 0).to_bytes(8, "little").hex()


class Responder(MockGDBServerResponder):
    """A server whose memory has different bytes at the address of x in the
    default address space and in address space 1."""

    def __init__(self):
        super().__init__()
        # The address space, address, length and thread of each memory read.
        self.reads = []
        self.bytes = {}
        # The code of leaf, which LLDB inspects to unwind it.
        self.store(0, LEAF_PC, b"\xc3")
        # The return address that the ret would pop.
        self.store(0, SP, RETURN_PC.to_bytes(8, "little"))
        self.store(1, X_ADDRESS, (42).to_bytes(4, "little"))
        self.store(0, X_ADDRESS, (7).to_bytes(4, "little"))

    def store(self, space, address, data):
        for offset, byte in enumerate(data):
            self.bytes[(space, address + offset)] = byte

    def qSupported(self, client_supported):
        return "PacketSize=3fff;QStartNoAckMode+;qXfer:features:read+;address-spaces+"

    def qXferRead(self, obj, annex, offset, length):
        if annex == "target.xml":
            return target_xml(), False
        return None, False

    def readRegister(self, regnum):
        return register_hex(REGISTER_NAMES[regnum])

    def readRegisters(self):
        return "".join(register_hex(name) for name in REGISTER_NAMES)

    def haltReason(self):
        return "T05thread:1;threads:1;"

    def x(self, addr, length):
        # Force the client onto the hex "m" read path.
        return ""

    def other(self, packet):
        if packet == "jAddressSpacesInfo":
            return escape_binary(json.dumps(ADDRESS_SPACES))
        return ""

    def _respond_impl(self, packet):
        # The base dispatcher can't parse the "address_space:<hex-id>;" and
        # "thread:<hex-id>;" fields of a read, so handle reads here.
        if not packet or packet[0] != "m":
            return super()._respond_impl(packet)
        location, *fields = packet[1:].split(";")
        address, length = (int(number, 16) for number in location.split(","))
        space, thread = 0, None
        for field in fields:
            key, _, value = field.partition(":")
            if key == "address_space":
                space = int(value, 16)
            elif key == "thread":
                thread = int(value, 16)
        self.reads.append((space, address, length, thread))
        return "".join(
            "%02x" % self.bytes.get((space, address + offset), 0)
            for offset in range(length)
        )


class TestCFAAddressSpace(GDBRemoteTestBase):
    @skipIfXmlSupportMissing
    @skipIfLLVMTargetMissing("X86")
    def test_frame_base_in_cfa_address_space(self):
        """Test that a variable relative to the CFA is read in the CFA's
        address space."""
        responder = Responder()
        self.server.responder = responder
        target = self.createTarget("cfa_address_space.yaml")
        process = self.connect(target)
        lldbutil.expect_state_changes(
            self, self.dbg.GetListener(), process, [lldb.eStateStopped]
        )

        thread = process.GetSelectedThread()
        frame = thread.GetFrameAtIndex(1)
        self.assertEqual(frame.GetFunctionName(), "f")
        self.assertEqual(frame.GetPC(), RETURN_PC)
        self.assertEqual(frame.GetCFA(), F_CFA)

        x = frame.FindVariable("x")
        self.assertSuccess(x.GetError())
        self.assertEqual(x.GetValueAsSigned(), 42)
        self.assertIn((1, X_ADDRESS, 4, thread.GetThreadID()), responder.reads)
