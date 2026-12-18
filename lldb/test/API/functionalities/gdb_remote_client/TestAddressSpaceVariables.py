"""
Test that a variable's address class, DW_AT_address_class in DWARF, puts its
location in that address space of the process.
"""

import json

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test.gdbclientutils import *
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase
from lldbsuite.test import lldbutil

# The tests load the module this far from its file addresses.
SLIDE = 0x400000

# The 4-byte ints in the process's memory, by address space and address.
MEMORY = {
    # File address 0x2000, where plain_var is.
    (0, SLIDE + 0x2000): 42,
    # File address 0x1000, where the variables of address class 3, 5 and 9
    # would be if their addresses were file addresses.
    (0, SLIDE + 0x1000): 1,
    # Address 0x20 of address space 1, through its flat aperture.
    (0, 0x10000 + 0x20): 100,
    (3, 0x1000): 300,
    (5, 0x1000): 500,
}

ADDRESS_SPACES = [
    {
        "name": "global",
        "space_id": 1,
        "is_thread_specific": False,
        "flat_aperture": {"base": 0x10000, "size": 0, "pointer_unit": 1},
    },
    {"name": "shared", "space_id": 3, "is_thread_specific": False},
    {"name": "private", "space_id": 5, "is_thread_specific": True},
]


class Responder(MockGDBServerResponder):
    """A server with the memory in MEMORY that reports the given address spaces."""

    def __init__(self, address_spaces=None):
        super().__init__()
        self.address_spaces = address_spaces
        # The address space, address, length and thread of each memory read.
        self.reads = []
        self.bytes = {}
        for (space, address), value in MEMORY.items():
            for offset, byte in enumerate(value.to_bytes(4, "little")):
                self.bytes[(space, address + offset)] = byte

    def qSupported(self, client_supported):
        features = "PacketSize=3fff;QStartNoAckMode+"
        if self.address_spaces is not None:
            features += ";address-spaces+"
        return features

    def x(self, addr, length):
        # Force the client onto the hex "m" read path.
        return ""

    def other(self, packet):
        if packet == "jAddressSpacesInfo" and self.address_spaces is not None:
            return escape_binary(json.dumps(self.address_spaces))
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


class TestAddressSpaceVariables(GDBRemoteTestBase):
    def connect_to(self, responder):
        self.server.responder = responder
        target = self.createTarget("address_space_variables.yaml")
        process = self.connect(target)
        lldbutil.expect_state_changes(
            self, self.dbg.GetListener(), process, [lldb.eStateStopped]
        )
        self.assertSuccess(
            target.SetModuleLoadAddress(target.GetModuleAtIndex(0), SLIDE)
        )
        return process

    def expect_variable(self, name, value):
        """Check that "target variable <name>" prints an int with this value."""
        self.expect(
            "target variable " + name,
            patterns=[r"(?m)^\(int\) %s = %s$" % (name, value)],
        )

    def test_address_class(self):
        """Test that a variable is read in the address space of its class."""
        responder = Responder(ADDRESS_SPACES)
        process = self.connect_to(responder)

        # The address of a variable of class 3 is an address in address space
        # 3, not a file address in the module.
        self.expect_variable("shared_var", 300)
        self.assertIn((3, 0x1000, 4, None), responder.reads)

        # A read in a thread specific address space names the thread.
        self.expect_variable("private_var", 500)
        thread_id = process.GetSelectedThread().GetThreadID()
        self.assertIn((5, 0x1000, 4, thread_id), responder.reads)

        # Address space 1 maps onto the default address space through its flat
        # aperture.
        self.expect_variable("global_var", 100)

        # An address space that the location expression names takes precedence
        # over the class.
        self.expect_variable("named_var", 500)

        # A value is not in memory, so the class doesn't apply to it.
        self.expect_variable("value_var", 7)

        # A variable without a class is at a file address in the module.
        self.expect_variable("plain_var", 42)

        # A class that names no address space of the process is an error.
        self.expect(
            "target variable unknown_var", substrs=["invalid address space id 9"]
        )

        # Looking up an address of the module finds a variable without a class
        # there, but not the variables with one.
        self.expect(
            "image lookup -v -a 0x%x" % (SLIDE + 0x2000),
            substrs=['name = "plain_var"'],
        )
        self.expect(
            "image lookup -v -a 0x%x" % (SLIDE + 0x1000),
            matching=False,
            substrs=["Variable:"],
        )

    def test_no_address_spaces(self):
        """Test that a process without address spaces ignores the class."""
        responder = Responder()
        self.connect_to(responder)

        # The address of a variable with a class is a file address in the
        # module, as it is for a variable without one.
        self.expect_variable("shared_var", 1)
        self.expect_variable("unknown_var", 1)
        self.expect_variable("plain_var", 42)
        self.assertTrue(responder.reads)
        self.assertTrue(all(read[0] == 0 for read in responder.reads))
