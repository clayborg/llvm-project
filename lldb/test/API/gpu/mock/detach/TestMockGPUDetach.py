"""
Test detaching from GPU targets.
"""

import os

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil
from lldbsuite.test.tools.gpu.gpu_testcase import GpuTestCaseBase


class TestMockGPUDetach(GpuTestCaseBase):
    NO_DEBUG_INFO_TESTCASE = True

    def setUp(self):
        super().setUp()
        self.source_spec = lldb.SBFileSpec("main.c")

    def run_to_the_gpu_target(self):
        self.build()
        _, process, _, _ = lldbutil.run_to_source_breakpoint(
            self, "// break here", self.source_spec
        )
        gpu_process = self.gpu_process
        self.assertTrue(gpu_process.IsValid(), "the plug-in connected its GPU target")
        return process, gpu_process

    def plugin_breakpoint_descriptions(self, target):
        """Return the `breakpoint list --internal` description of each
        breakpoint that the mock GPU plug-in set in target, all of which are in
        a.out."""
        self.dbg.SetSelectedTarget(target)
        self.runCmd("breakpoint list --internal")
        lines = self.res.GetOutput().splitlines()
        descriptions = [
            lines[i + 1]
            for i, line in enumerate(lines)
            if line == "Kind: GPU plug-in breakpoint" and "a.out" in lines[i + 1]
        ]
        self.assertTrue(descriptions, "the plug-in set no breakpoints")
        return descriptions

    def assert_plugin_breakpoints_disabled(self, target):
        """Check that each breakpoint that the mock GPU plug-in set in target
        is disabled."""
        for description in self.plugin_breakpoint_descriptions(target):
            self.assertIn("Options: disabled", description)

    def test_detach_the_gpu_target(self):
        """Detaching the GPU target leaves lldb-server running for the process,
        although the plug-in's GDB server shares lldb-server's main loop. It
        disables the plug-in's breakpoints in the process, such as the one on
        gpu_shlib_load, since the plug-in no longer needs them."""
        process, gpu_process = self.run_to_the_gpu_target()
        self.assertSuccess(gpu_process.Detach())
        self.assertState(gpu_process.GetState(), lldb.eStateDetached)
        self.assert_plugin_breakpoints_disabled(process.GetTarget())
        broadcaster = self.dbg.GetBroadcaster()
        listener = lldbutil.start_listening_from(
            broadcaster, lldb.SBDebugger.eBroadcastBitError
        )
        threads = lldbutil.continue_to_source_breakpoint(
            self, process, "// break again", self.source_spec
        )
        self.assertTrue(threads, "the process stopped at the breakpoint")
        errors = []
        event = lldb.SBEvent()
        while listener.GetNextEventForBroadcaster(broadcaster, event):
            diagnostic = lldb.SBDebugger.GetDiagnosticFromEvent(event)
            errors.append(diagnostic.GetValueForKey("message").GetStringValue(4096))
        self.assertEqual(errors, [], "lldb reported errors")

    def test_detach_detaches_the_gpu_target(self):
        """Detaching the process detaches its GPU target first, which lldb
        would otherwise leave stopped once the process has gone."""
        process, gpu_process = self.run_to_the_gpu_target()
        self.assertSuccess(process.Detach())
        self.assertState(gpu_process.GetState(), lldb.eStateDetached)
        self.assertState(process.GetState(), lldb.eStateDetached)

    def test_kill_detaches_the_gpu_target(self):
        """Killing the process detaches its GPU target first."""
        process, gpu_process = self.run_to_the_gpu_target()
        self.assertSuccess(process.Kill())
        self.assertState(gpu_process.GetState(), lldb.eStateDetached)
        self.assertState(process.GetState(), lldb.eStateExited)

    def test_kill_the_gpu_target(self):
        """Killing the GPU target detaches it instead, since the process owns
        the program and the mock GPU plug-in keeps the default
        kill_should_detach. Like a detach, it disables the plug-in's
        breakpoints in the process."""
        process, gpu_process = self.run_to_the_gpu_target()
        self.assertSuccess(gpu_process.Kill())
        self.assertState(gpu_process.GetState(), lldb.eStateDetached)
        self.assert_plugin_breakpoints_disabled(process.GetTarget())
        threads = lldbutil.continue_to_source_breakpoint(
            self, process, "// break again", self.source_spec
        )
        self.assertTrue(threads, "the process stopped at the breakpoint")

    def test_detach_that_cannot_detach_the_gpu_target(self):
        """A detach fails before the process detaches when the GPU target does
        not detach, since the GPU target would be left stopped without a
        debugger. lldb still debugs both, the process's breakpoints are
        enabled or disabled as they were, and the detach can be tried again."""
        # lldb-server inherits this, and the mock GPU plug-in then refuses to
        # detach the first time.
        os.environ["LLDB_MOCK_GPU_FAIL_DETACH"] = "1"
        self.addTearDownHook(lambda: os.environ.pop("LLDB_MOCK_GPU_FAIL_DETACH"))
        process, gpu_process = self.run_to_the_gpu_target()
        target = process.GetTarget()
        breakpoint = target.BreakpointCreateBySourceRegex(
            "// break again", self.source_spec
        )
        # The process passes these before the breakpoint above, and must not
        # stop at them.
        disabled = target.BreakpointCreateBySourceRegex(
            r"gpu_shlib_load\(\);", self.source_spec
        )
        self.assertEqual(disabled.GetNumLocations(), 1)
        disabled.SetEnabled(False)
        disabled_location = target.BreakpointCreateByName("gpu_shlib_load")
        self.assertEqual(disabled_location.GetNumLocations(), 1)
        disabled_location.GetLocationAtIndex(0).SetEnabled(False)
        error = process.Detach()
        self.assertTrue(error.Fail(), "the process detached")
        self.assertIn("could not detach from GPU process", error.GetCString())
        self.assertNotEqual(
            gpu_process.GetState(), lldb.eStateDetached, "the GPU target detached"
        )
        self.assertState(process.GetState(), lldb.eStateStopped)
        # The GPU target stays attached, so the plug-in's breakpoints in the
        # process are as they were: the one on gpu_initialize, which the
        # plug-in disabled when it connected, stays disabled, and the others,
        # such as the one on gpu_shlib_load, are enabled again. The description
        # of an enabled breakpoint shows no options.
        for description in self.plugin_breakpoint_descriptions(target):
            self.assertEqual(
                "Options: disabled" in description,
                "'gpu_initialize'" in description,
                description,
            )
        self.assertSuccess(process.Continue())
        for bp in (disabled, disabled_location):
            self.assertFalse(
                lldbutil.get_threads_stopped_at_breakpoint(process, bp),
                "the process stopped at a disabled breakpoint",
            )
        self.assertTrue(
            lldbutil.get_threads_stopped_at_breakpoint(process, breakpoint),
            "the process lost its breakpoint",
        )
        self.assertSuccess(process.Detach())
        self.assertState(gpu_process.GetState(), lldb.eStateDetached)
        self.assertState(process.GetState(), lldb.eStateDetached)
        self.assert_plugin_breakpoints_disabled(target)

    def test_kill_the_gpu_target_that_cannot_detach(self):
        """Killing the GPU target kills it when it does not detach. lldb no
        longer debugs it, so the kill disables the plug-in's breakpoints in the
        process, as a detach would, although the failed detach enabled them
        again."""
        # lldb-server inherits this, and the mock GPU plug-in then refuses to
        # detach the first time.
        os.environ["LLDB_MOCK_GPU_FAIL_DETACH"] = "1"
        self.addTearDownHook(lambda: os.environ.pop("LLDB_MOCK_GPU_FAIL_DETACH"))
        process, gpu_process = self.run_to_the_gpu_target()
        self.assertSuccess(gpu_process.Kill())
        self.assertState(gpu_process.GetState(), lldb.eStateExited)
        self.assert_plugin_breakpoints_disabled(process.GetTarget())
        threads = lldbutil.continue_to_source_breakpoint(
            self, process, "// break again", self.source_spec
        )
        self.assertTrue(threads, "the process stopped at the breakpoint")

    def test_detach_that_cannot_keep_the_process_stopped(self):
        """A detach that keeps the process stopped fails before it changes
        anything when lldb-server cannot do that, so the GPU target stays
        attached too."""
        process, gpu_process = self.run_to_the_gpu_target()
        self.assertFalse(process.Detach(True).Success(), "lldb-server kept it")
        self.assertSuccess(gpu_process.Detach(), "the GPU target was attached")
        self.assertSuccess(process.Detach())
