"""
Test the thread groups of an ordinary process: SBProcess.GetThreadGroups with
each group-by every process offers, and `thread list --group-by`.
"""

import os
import shutil

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil

SOURCE = "main.cpp"
NUM_WORKERS = 3


class ThreadGroupsTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def run_to_break(self):
        """Run to the stop where the main thread is at a breakpoint and the
        workers, which have no stop reason of their own, are sleeping."""
        self.build()
        _, self.process, self.thread, _ = lldbutil.run_to_source_breakpoint(
            self, "// break here", lldb.SBFileSpec(SOURCE)
        )
        self.assertEqual(self.process.GetNumThreads(), NUM_WORKERS + 1)
        self.tid = self.thread.GetThreadID()

    def get_groups(self, group_by):
        error = lldb.SBError()
        groups = self.process.GetThreadGroups(group_by, error)
        self.assertSuccess(error)
        self.assertTrue(groups.IsValid())
        return groups

    def check_all_threads_grouped_once(self, groups):
        tids = [t.GetThreadID() for group in groups for t in group]
        self.assertEqual(sorted(tids), sorted(t.GetThreadID() for t in self.process))

    def test_group_bys(self):
        """Test the group-bys a process reports, and that the first is the
        default."""
        self.run_to_break()
        infos = [
            self.process.GetThreadGroupByInfoAtIndex(i)
            for i in range(self.process.GetNumThreadGroupBys())
        ]
        names = [info.GetValueForKey("name").GetStringValue(64) for info in infos]
        self.assertEqual(names, ["stop-reason", "location", "pc", "stack"])
        for info in infos:
            self.assertTrue(info.GetValueForKey("description").GetStringValue(256))
        self.assertFalse(self.process.GetThreadGroupByInfoAtIndex(len(names)).IsValid())

        for default in (None, ""):
            self.assertEqual(self.get_groups(default).GetGroupBy(), "stop-reason")
        for name in names:
            self.assertEqual(self.get_groups(name).GetGroupBy(), name)

    def test_unknown_group_by(self):
        """Test that a group-by the process does not offer is an error that
        lists what it offers."""
        self.run_to_break()
        error = lldb.SBError()
        groups = self.process.GetThreadGroups("block", error)
        self.assertFalse(groups.IsValid())
        self.assertEqual(
            error.GetCString(),
            "unknown thread group-by 'block'; this process offers: "
            "stop-reason, location, pc, stack",
        )
        # An invalid list and an invalid group answer without a process.
        self.assertEqual(groups.GetSize(), 0)
        self.assertIsNone(groups.GetGroupBy())
        group = groups.GetGroupAtIndex(0)
        self.assertFalse(group.IsValid())
        self.assertEqual(group.GetNumThreads(), 0)
        self.assertFalse(group.HasStopReason())
        self.assertEqual(group.GetStopReason(), lldb.eStopReasonInvalid)
        self.assertEqual(group.GetRepresentativeThreadID(), lldb.LLDB_INVALID_THREAD_ID)
        self.assertFalse(group.GetAddress().IsValid())
        self.assertFalse(group.GetLineEntry().IsValid())
        self.assertFalse(group.GetThreadAtIndex(0).IsValid())
        self.assertFalse(group.GetExtendedInfo().IsValid())

    def test_stop_reason(self):
        """Test the groups by stop reason: the thread at the breakpoint, and
        the threads without a stop reason, which are grouped under none."""
        self.run_to_break()
        groups = self.get_groups("stop-reason")
        self.assertEqual(groups.GetStopID(), self.process.GetStopID())
        self.check_all_threads_grouped_once(groups)
        self.assertEqual(len(groups), 2)

        # Groups are in the order of their first thread, and the main thread
        # is the first thread.
        stopped, others = list(groups)
        self.assertEqual([stopped.GetIndex(), others.GetIndex()], [0, 1])
        self.assertTrue(stopped.HasStopReason())
        self.assertEqual(stopped.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertEqual(stopped.GetRepresentativeThreadID(), self.tid)
        self.assertEqual([t.GetThreadID() for t in stopped], [self.tid])
        self.assertEqual(stopped.GetIndexOfThread(self.tid), 0)
        self.assertEqual(groups.FindGroupOfThread(self.tid).GetIndex(), 0)

        self.assertTrue(others.HasStopReason())
        self.assertEqual(others.GetStopReason(), lldb.eStopReasonNone)
        self.assertEqual(len(others), NUM_WORKERS)
        self.assertEqual(others.GetIndexOfThread(self.tid), lldb.UINT32_MAX)
        worker = others.GetThreadAtIndex(NUM_WORKERS - 1)
        self.assertEqual(worker.GetStopReason(), lldb.eStopReasonNone)
        self.assertEqual(others.GetIndexOfThread(worker.GetThreadID()), NUM_WORKERS - 1)
        self.assertEqual(groups.FindGroupOfThread(worker.GetThreadID()).GetIndex(), 1)

        # Past the end, and a thread that is in no group.
        self.assertFalse(others.GetThreadAtIndex(NUM_WORKERS).IsValid())
        self.assertFalse(groups.GetGroupAtIndex(2).IsValid())
        self.assertFalse(groups.FindGroupOfThread(0).IsValid())

        # The groups of a group-by every process offers have no name, and an
        # ordinary process has nothing to add about a group or a thread.
        self.assertIsNone(stopped.GetName())
        self.assertFalse(stopped.GetExtendedInfo().IsValid())
        self.assertFalse(stopped.GetThreadExtendedInfoAtIndex(0).IsValid())

    def test_location(self):
        """Test the groups by location: the group of the thread at the
        breakpoint is the breakpoint's line."""
        self.run_to_break()
        groups = self.get_groups("location")
        self.check_all_threads_grouped_once(groups)
        # Every generic group-by keys on the stop reason too.
        self.assertTrue(all(group.HasStopReason() for group in groups))

        group = groups.FindGroupOfThread(self.tid)
        self.assertEqual(len(group), 1)
        self.assertEqual(group.GetStopReason(), lldb.eStopReasonBreakpoint)
        frame = self.thread.GetFrameAtIndex(0)
        self.assertEqual(group.GetAddress(), frame.GetPCAddress())
        self.assertEqual(group.GetAddress().GetFunction().GetName(), "main")
        self.assertEqual(group.GetAddress().GetModule(), frame.GetModule())
        line_entry = group.GetLineEntry()
        self.assertEqual(line_entry.GetFileSpec().GetFilename(), SOURCE)
        self.assertEqual(line_entry.GetLine(), line_number(SOURCE, "// break here"))

    def test_location_without_line_info(self):
        """Test that threads without line information are grouped by their
        function: no two such groups are the same function."""
        self.run_to_break()
        target = self.process.GetTarget()
        seen = set()
        for group in self.get_groups("location"):
            symbol = group.GetAddress().GetSymbol()
            if group.GetLineEntry().IsValid() or not symbol.IsValid():
                continue
            start = symbol.GetStartAddress().GetLoadAddress(target)
            for thread in group:
                frame_symbol = thread.GetFrameAtIndex(0).GetSymbol()
                self.assertEqual(
                    frame_symbol.GetStartAddress().GetLoadAddress(target), start
                )
            key = (group.GetStopReason(), start)
            self.assertNotIn(key, seen)
            seen.add(key)

    def test_location_with_source_map(self):
        """Test that a group's line entry has the source map applied."""
        self.run_to_break()
        # A mapping applies only where the mapped file exists.
        mapped = self.getBuildArtifact("mapped")
        os.mkdir(mapped)
        shutil.copy(os.path.join(self.getSourceDir(), SOURCE), mapped)
        self.runCmd(f"settings set target.source-map {self.getSourceDir()} {mapped}")
        group = self.get_groups("location").FindGroupOfThread(self.tid)
        self.assertEqual(group.GetLineEntry().GetFileSpec().GetDirectory(), mapped)
        # The address resolves to the file as the debug information names it.
        self.assertEqual(
            group.GetAddress().GetLineEntry().GetFileSpec().GetDirectory(),
            self.getSourceDir(),
        )

    def test_pc(self):
        """Test the groups by program counter: each group is one address."""
        self.run_to_break()
        groups = self.get_groups("pc")
        self.check_all_threads_grouped_once(groups)
        target = self.process.GetTarget()
        for group in groups:
            self.assertTrue(group.HasStopReason())
            self.assertEqual(group.GetNumLocations(), 1)
            self.assertEqual(
                {t.GetFrameAtIndex(0).GetPC() for t in group},
                {group.GetAddress().GetLoadAddress(target)},
            )
        group = groups.FindGroupOfThread(self.tid)
        self.assertEqual(group.GetStopReason(), lldb.eStopReasonBreakpoint)

    def test_stack(self):
        """Test the groups by call stack: the threads of a group have the
        same program counter in every frame."""
        self.run_to_break()
        groups = self.get_groups("stack")
        self.check_all_threads_grouped_once(groups)
        for group in groups:
            self.assertTrue(group.HasStopReason())
            stacks = {tuple(frame.GetPC() for frame in thread) for thread in group}
            self.assertEqual(len(stacks), 1)
        # No worker shares the main thread's stack.
        group = groups.FindGroupOfThread(self.tid)
        self.assertEqual(len(group), 1)
        self.assertEqual(group.GetStopReason(), lldb.eStopReasonBreakpoint)
        self.assertEqual(
            group.GetAddress(), self.thread.GetFrameAtIndex(0).GetPCAddress()
        )

    def test_list_after_resume(self):
        """Test that a list keeps describing the stop it was built for after
        the process stops again, and that a process that is running or has
        exited has no groups."""
        self.run_to_break()
        groups = self.get_groups("stop-reason")
        stop_id = groups.GetStopID()

        lldbutil.continue_to_source_breakpoint(
            self, self.process, "// break again", lldb.SBFileSpec(SOURCE)
        )
        self.assertEqual(groups.GetStopID(), stop_id)
        self.assertNotEqual(self.process.GetStopID(), stop_id)
        self.assertEqual([len(group) for group in groups], [1, NUM_WORKERS])
        # The main thread has moved on. Its group is still where it was.
        self.assertEqual(
            groups.GetGroupAtIndex(0).GetLineEntry().GetLine(),
            line_number(SOURCE, "// break here"),
        )
        self.assertEqual(
            self.get_groups("stop-reason").GetGroupAtIndex(0).GetLineEntry().GetLine(),
            line_number(SOURCE, "// break again"),
        )
        self.assertEqual(
            groups.GetGroupAtIndex(0).GetStopReason(), lldb.eStopReasonBreakpoint
        )
        self.assertEqual(
            self.get_groups("stop-reason").GetStopID(), self.process.GetStopID()
        )

        error = lldb.SBError()
        self.dbg.SetAsync(True)
        listener = self.dbg.GetListener()
        self.assertSuccess(self.process.Continue())
        lldbutil.expect_state_changes(
            self, listener, self.process, [lldb.eStateRunning]
        )
        self.assertFalse(self.process.GetThreadGroups(None, error).IsValid())
        self.assertEqual(error.GetCString(), "process is running")

        self.dbg.SetAsync(False)
        self.assertSuccess(self.process.Kill())
        self.assertFalse(self.process.GetThreadGroups(None, error).IsValid())
        self.assertEqual(error.GetCString(), "process is not stopped")

    def test_thread_list_group_by(self):
        """Test `thread list --group-by`, which prints one row per group."""
        self.run_to_break()
        line = line_number(SOURCE, "// break here")
        self.expect(
            "thread list --group-by stop-reason",
            substrs=[
                f"group #0: 1 thread, stop reason = breakpoint 1.1, main at "
                f"{SOURCE}:{line}",
                f"group #1: {NUM_WORKERS} threads, stop reason = none",
            ],
        )
        for group_by in ("location", "pc", "stack"):
            self.expect(
                f"thread list -g {group_by}",
                substrs=[
                    f"group #0: 1 thread, stop reason = breakpoint 1.1, main at "
                    f"{SOURCE}:{line}",
                    "stop reason = none",
                ],
            )
        self.expect(
            "thread list --group-by block",
            error=True,
            substrs=[
                "unknown thread group-by 'block'; this process offers: "
                "stop-reason, location, pc, stack"
            ],
        )
        # Without the option, there is one row per thread.
        self.expect("thread list", substrs=["group #"], matching=False)
        self.expect("thread list", substrs=["* thread #1"])
