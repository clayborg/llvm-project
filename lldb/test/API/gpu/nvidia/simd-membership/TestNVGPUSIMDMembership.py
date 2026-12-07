"""
Test that a write to a register that the lanes of a warp share reaches a lane
that joined the warp after an earlier stop.

A warp gains a lane only when a larger block lands on it, which is up to the
GPU, so a scripted server reports the stops, with a thread for each lane. The
test needs no GPU, only the SASS ABI, which says that a warp's lanes share UR4.
"""

from lldbsuite.test.gdbclientutils import MockGDBServerResponder
from lldbsuite.test.lldbgdbclient import GDBRemoteTestBase

# Threads 1 and 2 are in this SIMD group.
SIMD = 48

# UR4's number in TARGET_XML, where its DWARF number puts it in the class of
# 32-bit uniform registers.
UR4 = 1

TARGET_XML = """<?xml version="1.0"?>
<target version="1.0">
  <feature name="sass">
    <reg name="pc" bitsize="64" regnum="0" generic="pc"/>
    <reg name="UR4" bitsize="32" regnum="1" dwarf_regnum="0x0b000004"/>
  </feature>
</target>"""


class WarpResponder(MockGDBServerResponder):
    """Reports thread 1 at the first stop, and threads 1 and 2 after a resume.
    The threads share UR4."""

    ur4 = "11000000"

    def qXferRead(self, obj, annex, offset, length):
        if obj == "features" and annex == "target.xml":
            return TARGET_XML, False
        return None, False

    def haltReason(self):
        return "T05thread:1;simd:%d;threads:1;" % SIMD

    def cont(self):
        return "T05thread:1;simd:%d;threads:1,2;" % SIMD

    def threadStopInfo(self, threadnum):
        return "T05thread:%x;simd:%d;" % (threadnum, SIMD)

    def readRegister(self, register):
        return self.ur4 if register == UR4 else "00" * 8

    def writeRegister(self, register, value_hex):
        self.ur4 = value_hex
        return "OK"


class TestNVGPUSIMDMembership(GDBRemoteTestBase):
    def ur4(self, thread):
        return thread.GetFrameAtIndex(0).FindRegister("UR4")

    def test_simd_membership_refresh(self):
        self.server.responder = WarpResponder()
        target = self.dbg.CreateTargetWithFileAndTargetTriple("", "nvptx64-nvidia-cuda")
        process = self.connect(target)
        self.assertEqual(process.GetNumThreads(), 1)

        # A write makes lldb build the group, of one thread for now.
        thread_1 = process.GetThreadByID(1)
        self.assertTrue(self.ur4(thread_1).SetValueFromCString("0x22"))

        self.assertSuccess(process.Continue())
        self.assertEqual(process.GetNumThreads(), 2)
        thread_2 = process.GetThreadByID(2)

        # Have lldb cache the new thread's UR4, then write it through thread 1.
        self.assertEqual(self.ur4(thread_2).GetValueAsUnsigned(), 0x22)
        self.assertTrue(self.ur4(thread_1).SetValueFromCString("0x33"))
        self.assertEqual(self.ur4(thread_2).GetValueAsUnsigned(), 0x33)
