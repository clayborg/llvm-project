import itertools
import json
import math
import os
import re
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import lldb
from lldbsuite.test import configuration, lldbplatformutil, lldbtest_config, lldbutil
from lldbsuite.test.lldbtest import builder_module, line_number
from lldbsuite.test.tools.gpu import nvgpu_decorators
from lldbsuite.test.tools.gpu.gpu_testcase import GpuTestCaseBase

# A stop matcher receives the stopped GPU process and returns what the caller
# wants from that stop (a thread, a list of threads, ...) or None when the stop
# is not the one expected. Return None, not an empty list, for "no match".
StopMatcher = Callable[[lldb.SBProcess], Optional[Any]]

# A GPU thread's CUDA coordinates, (blockIdx, threadIdx), each as (x, y, z):
# what thread_coords returns.
ThreadCoords = Tuple[Tuple[int, int, int], Tuple[int, int, int]]

# The launch that a GPU thread belongs to, (context, grid ID): what thread_grid
# returns.
ThreadGrid = Tuple[int, int]

# The programs build_shared has built in this run, by test class and EXE.
_shared_builds: Dict[Tuple[type, str], str] = {}


def _with_gpu_check(setup):
    """Wrap a test's setUp. A test that needs a GPU is skipped before setUp
    runs, on a machine that cannot run a CUDA program or whose GPU does not
    meet the requirements of the method's @skipUnlessNVGPU marks, so that the
    base setUp does not delete the build directory of the last run. After
    setUp, it fails if the configured nvcc cannot build for this machine's
    GPUs."""

    def checked_setUp(self):
        needs_gpu = nvgpu_decorators.needs_gpu(self)
        if needs_gpu:
            reason = nvgpu_decorators.skip_reason(self)
            if reason:
                self.skipTest(reason)
        setup(self)
        if needs_gpu:
            self.fail_on_unusable_nvcc()

    return checked_setUp


class NVGPUTestCaseBase(GpuTestCaseBase):
    """
    Base class for NVIDIA GPU tests. A test that reads core files uses its
    subclass NVGPUCoreTestCaseBase (nvgpu_core_testcase.py), which adds making
    and loading core files.

    run_to_cpu_line(source, marker) launches the built program and runs the CPU
    to a marked line, the usual first step of a test. Its breakpoint matches the
    line exactly, so the copy lldb makes of it in the GPU target cannot move to
    device code.

    Which wait to use:

      continue_cpu_and_wait_for_gpu_to_stop
          The CPU is stopped and resuming it is what makes the GPU run and
          reach its next stop (the usual first GPU stop after launch).
      wait_for_gpu_to_stop
          The GPU is already running (attach, interrupt, step) and the test
          only needs to observe its next stop. Nothing is resumed.
      assert_gpu_stop(match)
          The GPU is stopped where the test expects; the current stop must
          satisfy `match` (a thread, the threads at a breakpoint id, ...).
          Nothing is resumed.
      continue_gpu_until(match)
          Resume the GPU until a later stop satisfies `match`. The current stop
          is never examined. Bounded by a continue count and a timeout.
      assert_gpu_stop_reason(reason), continue_gpu_until_stop_reason(reason)
          Shorthands for "a thread stopped for this reason".
      wait_for_stop(process)
          wait_for_gpu_to_stop for either process. For the CPU: the test
          resumed it, and needs it at one of its own breakpoints too. Nothing
          is resumed, except the CPU from target-sync stops (see below).
      wait_for_exit(process)
          The test resumed both processes and expects them to finish. Nothing
          is resumed, except the CPU from target-sync stops (see below).
      assert_exit_status(status)
          The same for both processes, which must exit with `status`.

    The verb says what happens to the GPU: `wait_for` and `assert` never resume
    it, `continue` does.

    When the GPU stops at a breakpoint or an exception, lldb-server stops the
    CPU too, with eStopReasonTargetSync: a "target-sync stop".
    NVGPU_DISABLE_CPU_STOP_ON_GPU_STOP=1 turns that off, and the helpers work
    either way. continue_gpu_until, wait_for_exit and wait_for_stop on the CPU
    resume the CPU from target-sync stops, since the program may need the CPU
    to run on: to launch a kernel, load a module or exit. continue_gpu_until
    still returns with the CPU stopped alongside the GPU.

    Each consumes only the state-changed events of the processes it waits on,
    so the other process's events stay queued for whoever waits on it, except
    that the helpers that resume the CPU consume its events too.
    """

    NO_DEBUG_INFO_TESTCASE = True

    # How long continue_gpu_until waits for the CPU's target-sync stop after a
    # GPU stop. The event is usually there already. The limit only matters for
    # a GPU stop that doesn't stop the CPU, one that isn't a breakpoint or an
    # exception.
    CPU_STOP_GRACE_SECONDS = 5

    # Tests on this base class debug a live CUDA program, so they need a GPU.
    # NVGPUCoreTestCaseBase sets this to False. A test class can set it too,
    # and @skipUnlessNVGPUDevice from nvgpu_decorators marks one method of a
    # class that needs no GPU. @skipUnlessNVGPU marks a method that needs more
    # of the GPU, such as a compute capability.
    NEEDS_GPU = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Many LLDB tests define setUp and call TestBase.setUp(self) directly,
        # which would bypass the check in setUp below, so wrap theirs too.
        if "setUp" in cls.__dict__:
            cls.setUp = _with_gpu_check(cls.__dict__["setUp"])

    @_with_gpu_check
    def setUp(self):
        super().setUp()

    def skip_without_gpu(self):
        """Skip this test on a machine that cannot run a CUDA program on a
        GPU, and on a remote platform."""
        reason = nvgpu_decorators.device_skip_reason()
        if reason:
            self.skipTest(reason)

    def fail_on_unusable_nvcc(self):
        """Fail this test if the configured nvcc cannot build a CUDA program for
        this machine's GPUs: a misconfigured machine must not look like one
        without a GPU."""
        error = nvgpu_decorators.nvcc_error()
        if error:
            self.fail(error)

    def build_shared(self, exe: str) -> str:
        """Build the test's program once for all the test methods of this
        class, with EXE set to `exe`, and return its path.

        The program is built in a directory of its own,
        `<Module>.<Class>.<exe>`, next to the per-method directories that
        build() uses. The first method of a run that asks for it builds it,
        after deleting what an earlier run left there; later methods of the
        class get the same path, since dotest runs a file's methods one after
        another in one process.

        Use this for a program that several test methods run unchanged, such
        as a copied sample. It takes no make variables: a test that builds
        variants of a program uses build() in each method. The program still
        runs in the method's own build directory, which stays empty, so a
        program that reads files from its working directory cannot use this as
        it is.
        """
        cls = type(self)
        path = _shared_builds.get((cls, exe))
        if path:
            return path

        build_dir_name = f"{cls.__module__}.{cls.__name__}.{exe}"
        build_dir = os.path.join(
            configuration.test_build_dir, self.mydir, build_dir_name
        )
        # Start from an empty directory, as TestBase.makeBuildDir does for a
        # method's directory.
        if os.path.isdir(build_dir):
            shutil.rmtree(build_dir)
        lldbutil.mkdir_p(build_dir)
        # No debug information variants: NO_DEBUG_INFO_TESTCASE runs each
        # method once.
        command = builder_module().getBuildCommand(
            debug_info=None,
            architecture=configuration.arch,
            dictionary=lldbplatformutil.finalize_build_dictionary({"EXE": exe}),
            testdir=self.mydir,
            testname=build_dir_name,
        )
        if command is None:
            raise Exception("Don't know how to build binary")
        self.runBuildCommand(command)
        path = os.path.join(build_dir, exe)
        _shared_builds[(cls, exe)] = path
        return path

    def make_shared_target(
        self, exe: str, args: Optional[List[str]] = None
    ) -> lldb.SBTarget:
        """Build the program with build_shared(exe) and return a target for
        it, for a test that sets breakpoints before the run. Every launch of
        the target passes `args` to the program, as `settings set
        target.run-args` does: the launches of the helpers here, and `run` or
        `process launch` without arguments."""
        target = lldbutil.run_to_breakpoint_make_target(
            self, self.build_shared(exe), in_cwd=False
        )
        if args:
            launch_info = target.GetLaunchInfo()
            launch_info.SetArguments(args, False)
            target.SetLaunchInfo(launch_info)
        return target

    def run_to_cpu_line(
        self,
        source: str,
        marker: str,
        exe_name: Optional[str] = None,
        target: Optional[lldb.SBTarget] = None,
    ) -> Tuple[lldb.SBTarget, lldb.SBProcess, lldb.SBThread, lldb.SBBreakpoint]:
        """Launch the built program and run the CPU to the line of `source`
        that contains `marker`, as lldbutil.run_to_line_breakpoint does. Return
        (target, process, thread, breakpoint). `exe_name` is a file in the
        method's build directory, a.out by default, or an absolute path such
        as build_shared returns. A test that sets breakpoints before the run
        creates the target itself and passes it as `target` instead.

        The breakpoint matches that line exactly. When lldb creates the GPU
        target it copies every CPU breakpoint into it. A copy that may move to
        the nearest code resolves in a cubin only inside a function that begins
        at or before the marked line, with one line of slack, so a marker on
        the line directly above a kernel's definition would stop the GPU in
        that kernel. An exact match never resolves to device code, so the
        layout of the program does not matter.
        """
        if target is None:
            exe_name = exe_name or "a.out"
            # An absolute exe_name, such as one from build_shared, is used as is.
            target = lldbutil.run_to_breakpoint_make_target(
                self, exe_name, in_cwd=not os.path.isabs(exe_name)
            )
        else:
            self.assertIsNone(exe_name, "pass exe_name or target, not both")
        line = line_number(source, marker)
        breakpoint = target.BreakpointCreateByLocation(
            lldb.SBFileSpec(source), line, 0, 0, lldb.SBFileSpecList(), False
        )
        self.assertGreater(
            breakpoint.GetNumLocations(),
            0,
            f"no CPU code at {source}:{line}, the line marked {marker!r}",
        )
        return lldbutil.run_to_breakpoint_do_run(self, target, breakpoint)

    def launch_and_wait_for_gpu_target(
        self, target: lldb.SBTarget, timeout_seconds: int = 60
    ) -> lldb.SBProcess:
        """Launch the program of `target` and wait for lldb to create the GPU
        target, which it does when the program initializes CUDA. Return the
        CPU process, which keeps running.

        This is for a program that makes no CUDA call before its first kernel
        launch: no CPU line before the launch has the GPU target in place, so
        run_to_cpu_line cannot bring it to a point where GPU breakpoints can be
        set. Set them on the CPU target before the run instead; lldb copies
        them into the GPU target when it creates it (see gpu_breakpoint_copy).

        The CPU target announces the GPU target with the event that lldb-dap
        uses to open a session for it, once the GPU process is connected and
        the breakpoints are copied.
        """

        def launch() -> lldb.SBProcess:
            process = target.LaunchSimple(
                None, None, self.get_process_working_directory()
            )
            self.assertTrue(process.IsValid(), "the program did not launch")
            return process

        return self._start_and_wait_for_gpu_target(target, launch, timeout_seconds)

    def continue_and_wait_for_gpu_target(
        self, timeout_seconds: int = 60
    ) -> lldb.SBProcess:
        """Resume the CPU process and wait for lldb to create the GPU target,
        as it does once a program that lldb attached to runs again and its CUDA
        driver attaches. Return the CPU process, which keeps running."""
        self.assertIsNone(self.gpu_target, "the GPU target exists already")
        process = self.cpu_process

        def resume() -> lldb.SBProcess:
            self.assertSuccess(process.Continue(), "continue CPU process")
            return process

        return self._start_and_wait_for_gpu_target(
            self.cpu_target, resume, timeout_seconds
        )

    @staticmethod
    def wait_until(predicate: Callable[[], bool], timeout_seconds: float = 60) -> bool:
        """Poll `predicate` until it returns true or `timeout_seconds` pass, and
        return whether it did. For what lldb has no event for, such as a file
        that the program creates."""
        deadline = time.monotonic() + timeout_seconds
        while not predicate():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.1)
        return True

    def _start_and_wait_for_gpu_target(
        self,
        target: lldb.SBTarget,
        start: Callable[[], lldb.SBProcess],
        timeout_seconds: int,
    ) -> lldb.SBProcess:
        """Call `start`, which launches or resumes the CPU process of `target`
        and returns it, and wait for lldb to create the GPU target. Return the
        CPU process."""
        self.setAsync(True)
        # A listener of its own, which takes only this event, so that the
        # state-changed events the other helpers wait for stay queued.
        listener = lldb.SBListener("nvgpu-test-gpu-target-created")
        broadcaster = target.GetBroadcaster()
        created_bit = lldb.SBTarget.eBroadcastBitNewTargetCreated
        self.assertEqual(
            listener.StartListeningForEvents(broadcaster, created_bit),
            created_bit,
            "listening for the GPU target's creation",
        )
        try:
            process = start()
            event = lldb.SBEvent()
            if not listener.WaitForEvent(math.ceil(timeout_seconds), event):
                # A program that fails before it initializes CUDA has exited
                # by now: say so, with what it printed, rather than that lldb
                # made no target.
                state = self.pull_state(process)
                if state == lldb.eStateExited:
                    self.fail(
                        f"the program exited (status {process.GetExitStatus()}) "
                        "without lldb creating a GPU target; its stdout:\n"
                        f"{self.read_stdout()}\nits stderr:\n{self.read_stderr()}"
                    )
                self.fail(
                    f"lldb created no GPU target within {timeout_seconds} s; the "
                    f"CPU process is {lldb.SBDebugger.StateAsCString(state)}"
                )
        finally:
            listener.StopListeningForEvents(broadcaster, created_bit)
        created = lldb.SBTarget.GetCreatedTargetFromEvent(event)
        self.assertTrue(created.IsValid(), "the event names no target")
        self.assertEqual(created, self.gpu_target, "the created target")
        self.assertTrue(self.gpu_process.IsValid(), "the GPU target has no process")
        return process

    @staticmethod
    def _breakpoint_settings(
        breakpoint: lldb.SBBreakpoint,
    ) -> Optional[Dict[str, Any]]:
        """Return what `breakpoint` stops at and how, as lldb serializes it:
        its resolver, filter, options and names, but neither its ID nor its
        locations. Return None if it does not serialize.

        The ignore count is left out: lldb serializes it, but each hit
        lowers it, so a copy that the GPU has hit no longer compares equal to
        the original. The hit count is not serialized."""
        stream = lldb.SBStream()
        if not breakpoint.SerializeToStructuredData().GetAsJSON(stream).Success():
            return None
        settings = json.loads(stream.GetData())
        settings["Breakpoint"]["BKPTOptions"].pop("IgnoreCount", None)
        return settings

    def gpu_breakpoint(self, source: str, marker: str) -> lldb.SBBreakpoint:
        """Set a breakpoint on the GPU target at the line of `source` that
        contains `marker`, as `breakpoint set -f -l` does while the GPU target
        is selected."""
        return self.gpu_target.BreakpointCreateByLocation(
            source, line_number(source, marker)
        )

    def gpu_breakpoint_copy(self, breakpoint: lldb.SBBreakpoint) -> lldb.SBBreakpoint:
        """Return the GPU target's copy of `breakpoint`, a breakpoint set on
        the CPU target before lldb created the GPU target, which copies every
        CPU breakpoint into it.

        The copy has the original's settings, names included, but not
        necessarily its ID: the GPU target numbers its breakpoints in the order
        it makes them, so once a CPU breakpoint has been deleted, the copy of
        one breakpoint has the ID of another. The copy is found by its settings
        instead, and must be the only GPU breakpoint with them;
        run_to_gpu_breakpoint names its breakpoint to tell it apart from an
        identical one.
        """
        settings = self._breakpoint_settings(breakpoint)
        self.assertIsNotNone(
            settings, f"{breakpoint} does not serialize, so its copy cannot be found"
        )
        copies = [
            candidate
            for candidate in self.gpu_target.breakpoint_iter()
            if self._breakpoint_settings(candidate) == settings
        ]
        self.assertEqual(
            len(copies),
            1,
            f"GPU breakpoints with the settings of {breakpoint}: "
            f"{[str(copy) for copy in copies]}",
        )
        return copies[0]

    def run_to_gpu_breakpoint(
        self, target: lldb.SBTarget, breakpoint: lldb.SBBreakpoint
    ) -> lldb.SBBreakpoint:
        """Launch the program of `target`, on which the test set `breakpoint`
        before the run, and wait for the GPU's first stop. Return the GPU
        target's copy of the breakpoint. This is what a user does with
        `breakpoint set` and `run`; see launch_and_wait_for_gpu_target for when
        a test needs it instead of run_to_cpu_line."""
        # The copy keeps the original's names, so a name of its own finds it
        # even beside an identical breakpoint.
        self.assertSuccess(
            breakpoint.AddNameWithErrorHandling(
                f"test_breakpoint_{breakpoint.GetID()}"
            ),
            f"naming {breakpoint}",
        )
        self.launch_and_wait_for_gpu_target(target)
        copy = self.gpu_breakpoint_copy(breakpoint)
        self.wait_for_gpu_to_stop()
        return copy

    def run_to_gpu_line(
        self,
        source: str,
        marker: str,
        exe_name: Optional[str] = None,
        target: Optional[lldb.SBTarget] = None,
        condition: Optional[str] = None,
    ) -> lldb.SBBreakpoint:
        """Set a breakpoint on the line of `source` that contains `marker`,
        with `condition` if one is given, before the run, and run the program
        to the GPU's first stop with run_to_gpu_breakpoint. Return the GPU
        target's copy of the breakpoint. `exe_name` and `target` are as for
        run_to_cpu_line.

        The line can be in a kernel's body. lldb also resolves such a line in
        the host code that launches the kernel, and disables that location
        once the GPU target exists, so the CPU does not stop there.
        """
        if target is None:
            exe_name = exe_name or "a.out"
            target = lldbutil.run_to_breakpoint_make_target(
                self, exe_name, in_cwd=not os.path.isabs(exe_name)
            )
        else:
            self.assertIsNone(exe_name, "pass exe_name or target, not both")
        breakpoint = target.BreakpointCreateByLocation(
            source, line_number(source, marker)
        )
        if condition:
            breakpoint.SetCondition(condition)
        return self.run_to_gpu_breakpoint(target, breakpoint)

    def assert_no_state_change(
        self, process: lldb.SBProcess, timeout_seconds: int
    ) -> None:
        """Fail if this process reports any state change during the interval."""
        event = lldb.SBEvent()
        if self.dbg.GetListener().WaitForEventForBroadcasterWithType(
            timeout_seconds,
            process.GetBroadcaster(),
            lldb.SBProcess.eBroadcastBitStateChanged,
            event,
        ):
            state = lldb.SBProcess.GetStateFromEvent(event)
            self.fail(
                f"{process} changed state to {lldb.SBDebugger.StateAsCString(state)}"
            )

    def _wait_for_event(
        self,
        listener: lldb.SBListener,
        broadcaster: lldb.SBBroadcaster,
        event: lldb.SBEvent,
        *,
        deadline: float,
        timeout_seconds: int,
        keep_cpu_running: bool,
    ) -> bool:
        """Wait until the monotonic `deadline` for a state change from `broadcaster`.

        With `keep_cpu_running`, wait in one-second slices, and resume the CPU
        if it sat in a target-sync stop for a whole slice with no GPU event.
        That happens when lldb resumed the GPU from a stop on its own: the
        CPU's stop then has no GPU stop to go with it.

        Don't resume the CPU sooner, or while a GPU event is queued. Its stop
        may belong to the GPU stop this wait is about to return, since the two
        events can arrive in either order, and resuming it would leave the CPU
        running past that stop. That can still happen when the GPU stops just
        as a slice ends, before its event reaches the listener.
        """
        mask = lldb.SBProcess.eBroadcastBitStateChanged
        if not keep_cpu_running:
            remaining = deadline - time.monotonic()
            return remaining > 0 and listener.WaitForEventForBroadcasterWithType(
                math.ceil(remaining), broadcaster, mask, event
            )
        cpu_was_held = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            if cpu_was_held and not listener.PeekAtNextEventForBroadcasterWithType(
                broadcaster, mask, lldb.SBEvent()
            ):
                self._keep_cpu_running(
                    deadline=deadline, timeout_seconds=timeout_seconds
                )
                if time.monotonic() >= deadline:
                    return False
            cpu_was_held = self._cpu_held_for_target_sync()
            if listener.WaitForEventForBroadcasterWithType(1, broadcaster, mask, event):
                return True

    def cpu_stops_with_gpu(self) -> bool:
        """Whether lldb-server stops the CPU when the GPU stops. It does unless
        NVGPU_DISABLE_CPU_STOP_ON_GPU_STOP is "1" in this process's
        environment, which lldb-server inherits."""
        return os.environ.get("NVGPU_DISABLE_CPU_STOP_ON_GPU_STOP") != "1"

    def pull_state(self, process: lldb.SBProcess) -> int:
        """Pull the queued state-changed events of `process` (CPU or GPU)
        without waiting, and return its latest state. A restarted stop counts
        as running.

        GetState() is only updated as events are pulled, so until then it can
        be out of date. SBProcess.Stop() fails unless the process looks
        running, so pull the GPU's events before interrupting it.
        """
        listener = self.dbg.GetListener()
        broadcaster = process.GetBroadcaster()
        state = process.GetState()
        event = lldb.SBEvent()
        while listener.GetNextEventForBroadcasterWithType(
            broadcaster, lldb.SBProcess.eBroadcastBitStateChanged, event
        ):
            state = lldb.SBProcess.GetStateFromEvent(event)
            if state == lldb.eStateStopped and lldb.SBProcess.GetRestartedFromEvent(
                event
            ):
                state = lldb.eStateRunning
        return state

    def _cpu_stopped_only_for_target_sync(self) -> bool:
        """Whether the stopped CPU is in a target-sync stop only: some thread
        reports target sync and none stopped for anything else."""
        reasons = {thread.GetStopReason() for thread in self.cpu_process.threads}
        return lldb.eStopReasonTargetSync in reasons and reasons <= {
            lldb.eStopReasonNone,
            lldb.eStopReasonTargetSync,
        }

    def _cpu_held_for_target_sync(self) -> bool:
        """Pull the CPU's queued events, then return whether it is in a
        target-sync stop only."""
        return (
            bool(self.cpu_process)
            and self.pull_state(self.cpu_process) == lldb.eStateStopped
            and self._cpu_stopped_only_for_target_sync()
        )

    def _settle_cpu(self, timeout_seconds: int) -> None:
        """After a GPU stop, wait up to `timeout_seconds` for the CPU to stop
        too, and pull its stop event. Not every GPU stop stops the CPU, so
        running out of time is not a failure.

        Without this, a CPU that has stopped can still look running. Teardown
        then interrupts it and waits for a stop that never comes, for the
        whole target.process.interrupt-timeout.
        """
        listener = self.dbg.GetListener()
        broadcaster = self.cpu_process.GetBroadcaster()
        deadline = time.monotonic() + timeout_seconds
        state = self.pull_state(self.cpu_process)
        while state == lldb.eStateRunning:
            remaining = deadline - time.monotonic()
            event = lldb.SBEvent()
            if remaining <= 0 or not listener.WaitForEventForBroadcasterWithType(
                math.ceil(remaining),
                broadcaster,
                lldb.SBProcess.eBroadcastBitStateChanged,
                event,
            ):
                return
            state = lldb.SBProcess.GetStateFromEvent(event)
            if state == lldb.eStateStopped and lldb.SBProcess.GetRestartedFromEvent(
                event
            ):
                state = lldb.eStateRunning

    def _keep_cpu_running(
        self, *, deadline: float, timeout_seconds: Optional[int] = None
    ) -> None:
        """Resume the CPU only from a target-sync stop, if one has arrived.

        Wait for the running event until the caller's monotonic `deadline`.
        For a standalone resume, report the time available at entry.
        """
        if timeout_seconds is None:
            timeout_seconds = max(0, math.ceil(deadline - time.monotonic()))
        if not self._cpu_held_for_target_sync():
            return
        # A continue in synchronous mode would wait for the next stop and
        # take its event, which the wait below expects.
        self.setAsync(True)
        cpu_process = self.cpu_process
        self.assertSuccess(cpu_process.Continue(), "continue CPU process")
        # Pull the running event now. Otherwise the CPU still looks stopped,
        # and the next call would try to resume it again.
        self._wait_for_state(
            cpu_process,
            lldb.eStateRunning,
            "resume",
            deadline=deadline,
            timeout_seconds=timeout_seconds,
        )

    def _wait_for_state(
        self,
        process: lldb.SBProcess,
        wanted: int,
        action: str,
        *,
        deadline: float,
        timeout_seconds: int,
        keep_cpu_running: bool = False,
    ) -> None:
        """Pull the state-changed events of `process` until it enters `wanted`.

        `deadline` is a `time.monotonic()` value that bounds the whole wait,
        including restarted stops and CPU resumes. `timeout_seconds` is the
        original limit for diagnostics.

        Skip stops that lldb restarted on its own. Ignore running events
        unless waiting for the CPU to resume. With `keep_cpu_running`,
        resume the CPU from target-sync stops and skip those stops too.

        An unexpected state fails the test. Include the exit status
        and description to distinguish a lost connection to lldb-server
        (status -1) from the program ending.
        """
        what = "GPU" if process.GetTarget() == self.gpu_target else "CPU"
        listener = self.dbg.GetListener()
        broadcaster = process.GetBroadcaster()
        events = restarted = 0
        while True:
            event = lldb.SBEvent()
            if not self._wait_for_event(
                listener,
                broadcaster,
                event,
                deadline=deadline,
                timeout_seconds=timeout_seconds,
                keep_cpu_running=keep_cpu_running and what == "GPU",
            ):
                self.fail(
                    f"{what} process did not {action} within {timeout_seconds} s "
                    f"(state changes={events}, restarted stops={restarted})"
                    f"{self._describe_other_process(process)}"
                )
            events += 1
            state = lldb.SBProcess.GetStateFromEvent(event)
            if state == lldb.eStateStopped and lldb.SBProcess.GetRestartedFromEvent(
                event
            ):
                restarted += 1
                continue
            if (
                keep_cpu_running
                and what == "CPU"
                and state == lldb.eStateStopped
                and self._cpu_stopped_only_for_target_sync()
            ):
                # The CPU stopped only because the GPU did.
                self._keep_cpu_running(
                    deadline=deadline, timeout_seconds=timeout_seconds
                )
                continue
            if state == wanted:
                return
            if state == lldb.eStateRunning:
                continue
            if state == lldb.eStateExited:
                status = process.GetExitStatus()
                description = process.GetExitDescription()
                if description:
                    entered = f"exited (status {status}: {description})"
                else:
                    entered = f"exited (status {status})"
            else:
                entered = f"entered state {lldb.SBDebugger.StateAsCString(state)}"
                if state == lldb.eStateStopped:
                    entered += self._describe_stop(process)
            if (
                what == "GPU"
                and state == lldb.eStateStopped
                and self.cpu_stops_with_gpu()
                and self.cpu_process
            ):
                # lldb-server stopped the CPU with the GPU. Pull that stop
                # before failing: tearDown kills a CPU that still looks
                # running by interrupting it and waiting the whole interrupt
                # timeout for a stop that is already queued.
                self._settle_cpu(self.CPU_STOP_GRACE_SECONDS)
            self.fail(f"expected the {what} process to {action}, but it {entered}")

    @staticmethod
    def _describe_stop(process: lldb.SBProcess) -> str:
        """Say why and where the stopped `process` stopped, for a failure
        message: the stop description and function of its first thread with
        a stop reason, or nothing if none has one."""
        for thread in process.threads:
            if thread.GetStopReason() in (
                lldb.eStopReasonNone,
                lldb.eStopReasonInvalid,
            ):
                continue
            return (
                f" ({thread.GetStopDescription(256)} "
                f"in {thread.frame[0].GetFunctionName()})"
            )
        return ""

    def _describe_other_process(self, process: lldb.SBProcess) -> str:
        """Say what the other process, the CPU's for the GPU and the GPU's for
        the CPU, is doing, for the message of a wait on `process` that timed
        out: the usual cause is that the other one holds it up, stopped at a
        breakpoint of its own. This pulls the other process's events, which
        only a test that is failing anyway may do."""
        if process.GetTarget() == self.gpu_target:
            other, what = self.cpu_process, "CPU"
        else:
            other, what = self.gpu_process, "GPU"
        if not other:
            return ""
        state = self.pull_state(other)
        if state == lldb.eStateExited:
            return f"; the {what} process exited (status {other.GetExitStatus()})"
        doing = lldb.SBDebugger.StateAsCString(state)
        if state == lldb.eStateStopped:
            doing += self._describe_stop(other)
        return f"; the {what} process is {doing}"

    def wait_for_stop(self, process: lldb.SBProcess, timeout_seconds: int = 60) -> None:
        """Wait for `process` (CPU or GPU), which is running, to stop.

        Nothing is resumed, except that a wait on the CPU resumes it from
        target-sync stops, since the test wants a stop of the CPU's own.
        """
        keep_cpu_running = (
            process.GetTarget() != self.gpu_target and self.cpu_stops_with_gpu()
        )
        self._wait_for_state(
            process,
            lldb.eStateStopped,
            "stop",
            deadline=time.monotonic() + timeout_seconds,
            timeout_seconds=timeout_seconds,
            keep_cpu_running=keep_cpu_running,
        )

    def wait_for_exit(self, process: lldb.SBProcess, timeout_seconds: int = 60) -> int:
        """Wait for `process` (CPU or GPU) to exit and return its exit status.

        The test resumes the processes first; a CPU in a target-sync stop is
        resumed here. Any other stop fails the test, so a program that stops
        again instead of finishing fails instead of hanging.
        """
        keep_cpu_running = self.cpu_stops_with_gpu()
        # An earlier wait on the GPU may already have pulled the CPU's exit.
        if keep_cpu_running and process.GetState() == lldb.eStateExited:
            return process.GetExitStatus()
        deadline = time.monotonic() + timeout_seconds
        if keep_cpu_running and process.GetTarget() == self.gpu_target:
            # The GPU is already resumed, so the CPU's target-sync stop is from
            # an earlier GPU stop and safe to resume now, which saves a slice in
            # _wait_for_event. Not before a wait on the CPU: this pulls the
            # CPU's events, and that wait needs its exit event.
            self._keep_cpu_running(deadline=deadline, timeout_seconds=timeout_seconds)
        self._wait_for_state(
            process,
            lldb.eStateExited,
            "exit",
            deadline=deadline,
            timeout_seconds=timeout_seconds,
            keep_cpu_running=keep_cpu_running,
        )
        return process.GetExitStatus()

    def assert_exit_status(self, status: int, timeout_seconds: int = 60) -> None:
        """Both processes, which the test resumed, must exit with `status`.
        Nothing is resumed."""
        # The GPU first: if it stops instead, that fails here at once, while
        # the CPU would only wait for it until the timeout.
        for process, what in ((self.gpu_process, "GPU"), (self.cpu_process, "CPU")):
            self.assertEqual(
                self.wait_for_exit(process, timeout_seconds),
                status,
                f"{what} exit status ({process.GetExitDescription() or 'no description'})",
            )

    def continue_gpu_to_exit(
        self, status: int = 0, keep_breakpoints: bool = False
    ) -> None:
        """Let the program run to its end: delete the GPU target's
        breakpoints, unless `keep_breakpoints` is set, resume the GPU, and
        check that both processes exit with `status`. With the breakpoints
        kept, a stop at one of them fails the test."""
        if not keep_breakpoints:
            self.gpu_target.DeleteAllBreakpoints()
        self.setAsync(True)
        self.assertSuccess(self.gpu_process.Continue(), "continue GPU process")
        self.assert_exit_status(status)

    @staticmethod
    def _drain(read: Callable[[int], str]) -> str:
        """Return everything that `read`, GetSTDOUT or GetSTDERR of a process,
        has that the test has not read yet."""
        chunks = []
        while chunk := read(4096):
            chunks.append(chunk)
        return "".join(chunks)

    def read_stdout(self) -> str:
        """Return what the CPU process wrote to stdout that the test has not
        read yet. lldb collects it on a thread of its own, so output the
        program has just written may not be here yet."""
        return self._drain(self.cpu_process.GetSTDOUT)

    def read_stderr(self) -> str:
        """Return what the CPU process wrote to stderr that the test has not
        read yet, as read_stdout does for stdout."""
        return self._drain(self.cpu_process.GetSTDERR)

    def assert_stdout_contains(self, *texts: str) -> None:
        """What the CPU process has written to stdout since the test last read
        it must contain each of `texts`. A failure shows the whole output,
        which assertIn on its own cuts to 80 characters."""
        stdout = self.read_stdout()
        for text in texts:
            self.assertIn(text, stdout, f"in the program's output:\n{stdout}")

    def wait_for_gpu_to_stop(
        self, timeout_seconds: int = 60, *, keep_cpu_running: bool = False
    ) -> None:
        """Wait for the running GPU process to stop.

        Nothing is resumed, unless `keep_cpu_running` is set: then a CPU left
        in a target-sync stop with no GPU stop to go with it is resumed (see
        _wait_for_event).
        """
        self._wait_for_state(
            self.gpu_process,
            lldb.eStateStopped,
            "stop",
            deadline=time.monotonic() + timeout_seconds,
            timeout_seconds=timeout_seconds,
            keep_cpu_running=keep_cpu_running and self.cpu_stops_with_gpu(),
        )

    def continue_cpu_and_wait_for_gpu_to_stop(self, timeout_seconds: int = 60):
        """Resume the CPU process and wait for the GPU process to stop.

        The GPU target must already exist. This is the usual way to reach the
        first GPU stop: the CPU sits at a breakpoint before the kernel launch and
        resuming it lets the kernel run to its breakpoint or exception.
        """
        self.setAsync(True)
        error = self.cpu_process.Continue()
        self.assertSuccess(error, "continue CPU process")
        self.wait_for_gpu_to_stop(timeout_seconds)

    def _describe_gpu_threads(self, limit: int = 8) -> str:
        """A short listing of GPU threads for assertion messages, one per line.

        Threads that stopped for a reason are listed first, since they are almost
        always the ones a failed lookup is about; a kernel can have thousands of
        idle lanes, so the listing is capped at `limit`.
        """
        stopped = []
        idle = []
        for thread in self.gpu_process.threads:
            if thread.GetStopReason() == lldb.eStopReasonNone:
                idle.append(f"  #{thread.idx} {thread.GetName()}")
            else:
                stopped.append(
                    f"  #{thread.idx} {thread.GetName()}  [{thread.GetStopDescription(256)}]"
                )
        lines = (stopped + idle)[:limit]
        total = len(stopped) + len(idle)
        if total > limit:
            lines.append(f"  ... ({total} total, {len(stopped)} with a stop reason)")
        return "\n".join(lines)

    def find_some_thread(
        self,
        condition: Callable[[lldb.SBThread], bool],
        description: str = "matching the condition",
    ) -> lldb.SBThread:
        """Return the first GPU thread satisfying `condition`.

        Fails the test with a message listing the threads when none matches, instead
        of raising StopIteration from inside the test body.
        """
        thread = next(filter(condition, self.gpu_process.threads), None)
        if thread is None:
            self.fail(
                f"no GPU thread {description}; GPU threads:\n{self._describe_gpu_threads()}"
            )
        return thread

    def find_thread_by_name(self, name: str) -> lldb.SBThread:
        """Return the first GPU thread whose name contains `name`; fail if none does."""
        return self.find_some_thread(
            lambda thread: name in thread.GetName(),
            description=f"with {name!r} in its name",
        )

    def find_thread_by_stop_reason(self, stop_reason: int) -> lldb.SBThread:
        """Return the first GPU thread with the given stop reason; fail if none has."""
        return self.find_some_thread(
            lambda thread: thread.GetStopReason() == stop_reason,
            description=f"with stop reason {lldbutil.stop_reason_to_str(stop_reason)}",
        )

    def assert_gpu_stop(
        self,
        match: StopMatcher,
        *,
        description: str = "matching the condition",
    ) -> Any:
        """The current GPU stop must satisfy `match`; return its result.

        Nothing is resumed: use this when the test already brought the GPU to the
        stop it wants to inspect. `description` names what was expected in the
        failure message.
        """
        found = match(self.gpu_process)
        if found is None:
            self.fail(
                f"current GPU stop is not {description}; "
                f"GPU threads:\n{self._describe_gpu_threads()}"
            )
        return found

    def continue_gpu_until(
        self,
        match: StopMatcher,
        *,
        timeout_seconds: int = 60,
        max_continues: int = 16,
        description: str = "matching the condition",
    ) -> Any:
        """Resume the GPU process until a later stop satisfies `match`; return its result.

        The current stop is never examined. If the GPU is already where the test
        wants it, call assert_gpu_stop instead.

        Two bounds keep a wrong expectation from hanging the test:

        - `timeout_seconds` is how long one resume may take to reach the next
          stop. It catches a kernel that runs on without stopping.
        - `max_continues` is how many resumes are made in total. It catches a
          sticky stop, such as a fatal exception: every resume stops again at
          the same place within milliseconds, so the timeout never fires and
          only the count ends the loop.

        More than one resume can be legitimate, because several warps hitting
        one breakpoint may arrive as several stops. Even so, give each check its
        own anchor (a breakpoint or function) and match on it, so a mismatch
        fails on the first resume instead of consuming the stops that belong to
        later checks.

        A CPU in a target-sync stop is resumed along with the GPU. After each
        GPU stop, this waits briefly for the CPU's matching stop, so that both
        processes are stopped when it returns.
        """
        self.setAsync(True)
        keep_cpu_running = self.cpu_stops_with_gpu()
        for _ in range(max_continues):
            deadline = time.monotonic() + timeout_seconds
            if keep_cpu_running:
                self._keep_cpu_running(
                    deadline=deadline, timeout_seconds=timeout_seconds
                )
            error = self.gpu_process.Continue()
            self.assertSuccess(error, "continue GPU process")
            self._wait_for_state(
                self.gpu_process,
                lldb.eStateStopped,
                "stop",
                deadline=deadline,
                timeout_seconds=timeout_seconds,
                keep_cpu_running=keep_cpu_running,
            )
            if keep_cpu_running:
                self._settle_cpu(self.CPU_STOP_GRACE_SECONDS)
            found = match(self.gpu_process)
            if found is not None:
                return found
        self.fail(
            f"no GPU stop {description} within {max_continues} continues; "
            f"GPU threads:\n{self._describe_gpu_threads()}"
        )

    @staticmethod
    def _stop_reason_matcher(stop_reason: int, thread_index: Optional[int]):
        """Build the (match, description) pair shared by the *_gpu_stop_reason helpers.

        When `thread_index` is given only that thread is checked (an index past
        the end yields an invalid thread whose stop reason is eStopReasonInvalid,
        which never matches); otherwise the first thread with the reason is
        returned.
        """

        def match(process: lldb.SBProcess) -> Optional[lldb.SBThread]:
            if thread_index is not None:
                thread = process.GetThreadAtIndex(thread_index)
                return thread if thread.GetStopReason() == stop_reason else None
            return next(
                (t for t in process.threads if t.GetStopReason() == stop_reason),
                None,
            )

        reason = lldbutil.stop_reason_to_str(stop_reason)
        where = f"thread {thread_index}" if thread_index is not None else "a thread"
        return match, f"with {where} stopped for {reason}"

    def assert_stopped_by_signal(self, thread: lldb.SBThread, name: str) -> None:
        """Check that the thread stopped for the named target signal."""
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonSignal)
        self.assertEqual(
            thread.GetStopReasonDataAtIndex(0),
            thread.GetProcess().GetUnixSignals().GetSignalNumberFromName(name),
            thread.GetStopDescription(256),
        )

    def assert_gpu_stop_reason(
        self, stop_reason: int, *, thread_index: Optional[int] = None
    ) -> lldb.SBThread:
        """The current GPU stop must have a thread stopped for `stop_reason`."""
        match, description = self._stop_reason_matcher(stop_reason, thread_index)
        return self.assert_gpu_stop(match, description=description)

    def continue_gpu_until_stop_reason(
        self,
        stop_reason: int,
        *,
        thread_index: Optional[int] = None,
        timeout_seconds: int = 60,
        max_continues: int = 16,
    ) -> lldb.SBThread:
        """Resume the GPU process until a thread stops for `stop_reason`.

        Bounds are as in continue_gpu_until.
        """
        match, description = self._stop_reason_matcher(stop_reason, thread_index)
        return self.continue_gpu_until(
            match,
            timeout_seconds=timeout_seconds,
            max_continues=max_continues,
            description=description,
        )

    @staticmethod
    def _breakpoint_matcher(breakpoint: Union[lldb.SBBreakpoint, int]):
        """Build the (match, description) pair shared by the *_breakpoint helpers.

        The match is the list of threads stopped at `breakpoint`, an
        SBBreakpoint or a breakpoint ID. A stop reports its breakpoints by ID,
        so the ID finds the threads at a breakpoint that no longer exists, such
        as a one-shot breakpoint after its hit.
        """
        if isinstance(breakpoint, lldb.SBBreakpoint):
            breakpoint_id = breakpoint.GetID()
            description = f"at {breakpoint}"
        else:
            breakpoint_id = breakpoint
            description = f"at breakpoint {breakpoint_id}"

        def match(process: lldb.SBProcess) -> Optional[List[lldb.SBThread]]:
            threads = lldbutil.get_threads_stopped_at_breakpoint_id(
                process, breakpoint_id
            )
            return threads or None

        return match, description

    def assert_gpu_stop_at_breakpoint(
        self, breakpoint: Union[lldb.SBBreakpoint, int]
    ) -> List[lldb.SBThread]:
        """The current GPU stop must have threads stopped at `breakpoint`, an
        SBBreakpoint or a breakpoint ID; return them."""
        match, description = self._breakpoint_matcher(breakpoint)
        return self.assert_gpu_stop(match, description=description)

    def one_thread_at(self, breakpoint: Union[lldb.SBBreakpoint, int]) -> lldb.SBThread:
        """The current GPU stop must have exactly one thread at `breakpoint`,
        as at a breakpoint in a kernel of one thread or a thread-specific
        breakpoint; return it."""
        threads = self.assert_gpu_stop_at_breakpoint(breakpoint)
        self.assertEqual(len(threads), 1, f"threads stopped at {breakpoint}")
        return threads[0]

    def continue_gpu_until_breakpoint(
        self,
        breakpoint: Union[lldb.SBBreakpoint, int],
        *,
        timeout_seconds: int = 60,
        max_continues: int = 16,
    ) -> List[lldb.SBThread]:
        """Resume the GPU process until threads stop at `breakpoint`, an
        SBBreakpoint or a breakpoint ID; return them.

        Bounds are as in continue_gpu_until.
        """
        match, description = self._breakpoint_matcher(breakpoint)
        return self.continue_gpu_until(
            match,
            timeout_seconds=timeout_seconds,
            max_continues=max_continues,
            description=description,
        )

    def continue_gpu_to_same_breakpoint(self, breakpoint: lldb.SBBreakpoint) -> None:
        """Continue once from a hit to the next hit of the same breakpoint.
        Check that the GPU client sends a plain continue and leaves the
        breakpoint installed."""
        self.assert_gpu_stop_at_breakpoint(breakpoint)
        sent = self.gpu_packets_sent_during(
            lambda: self.continue_gpu_until_breakpoint(breakpoint, max_continues=1)
        )
        self.assertEqual(
            sum("$c#" in line or "$vCont;c" in line for line in sent),
            1,
            f"expected one continue packet among:\n{sent}",
        )
        # A step is a bare `s` or `S<signal>` packet, or an `s` or `S` action
        # in a `vCont` packet, which lldb puts after the `c` actions.
        step_or_breakpoint = re.compile(r"\$([zZ]0,|[sS][0-9a-f]*#|vCont[^#]*;[sS])")
        mutations = [line for line in sent if step_or_breakpoint.search(line)]
        self.assertEqual(mutations, [], "breakpoint and step packets between two stops")

    def reported_breakpoints(self, thread: lldb.SBThread) -> Dict[int, int]:
        """The breakpoints that `thread`'s stop reports, as breakpoint ID to
        the ID of the location the thread is at. A stop reports every
        breakpoint with a location at the PC."""
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonBreakpoint)
        # The stop reason data is (breakpoint ID, location ID) pairs.
        data = [
            thread.GetStopReasonDataAtIndex(index)
            for index in range(thread.GetStopReasonDataCount())
        ]
        return dict(zip(data[0::2], data[1::2]))

    def keep_one_location(self, breakpoint: lldb.SBBreakpoint) -> None:
        """Disable every location of `breakpoint`, a breakpoint on a line,
        but one, so that a thread stops once each time it runs the line, in
        the code of the function that holds the line.

        lldb gives a line a location in each block that has code for it,
        whether that is the function, a scope nested in it, or a function
        inlined into it. So a line that calls an inlined function can have a
        location inside that function, where frame 0 is the inlined function,
        and a line can have several locations in its function's own code.
        Which lines do depends on the GPU and the toolkit. A thread stops at
        each location it runs through.

        The location kept is the one at the lowest address that is not
        inside an inlined function. The function that holds the line must not
        itself be inlined, or it has no such location.

        Call this once the breakpoint has its locations. A breakpoint set
        before the kernel's module loads gets them as the module loads, so the
        GPU can first stop at a location that this disables. If the GPU is
        stopped at the breakpoint and no thread is at the location kept, this
        resumes the GPU until threads stop there.
        """
        own = [
            location
            for location in breakpoint.locations
            if not location.GetAddress()
            .GetBlock()
            .GetContainingInlinedBlock()
            .IsValid()
        ]
        self.assertTrue(own, f"{breakpoint} has no location outside inlined functions")
        kept = min(own, key=lambda location: location.GetLoadAddress())
        for location in breakpoint.locations:
            if location.GetID() != kept.GetID():
                location.SetEnabled(False)
        stopped = lldbutil.get_threads_stopped_at_breakpoint_id(
            self.gpu_process, breakpoint.GetID()
        )
        at_kept = [
            thread
            for thread in stopped
            if self.reported_breakpoints(thread)[breakpoint.GetID()] == kept.GetID()
        ]
        if stopped and not at_kept:
            self.continue_gpu_until_breakpoint(breakpoint)

    def for_each_thread_at_breakpoint(
        self,
        breakpoint: lldb.SBBreakpoint,
        count: int,
        check: Optional[Callable[[lldb.SBThread], None]] = None,
        *,
        by_launch: bool = False,
    ) -> Union[Set[ThreadCoords], Set[Tuple[ThreadGrid, ThreadCoords]]]:
        """Run `check` on each thread that the current GPU stop has at
        `breakpoint`, then resume the GPU until `count` threads in all have
        stopped there, running `check` on each as it stops. Return the
        threads' thread_coords.

        The threads that reach one breakpoint do not always stop at once: a
        warp can arrive in a stop of its own. A thread that stops there twice
        fails the test, since the program then went past where the test
        expected every thread to stop.

        A thread is told apart from the others by its thread_coords. When
        several launches can stop at `breakpoint`, whose threads have the
        same block and thread indices, pass `by_launch`: a thread is then
        told apart by its thread_grid too, and the result holds
        (thread_grid, thread_coords) pairs.
        """
        seen = set()
        stopped = self.assert_gpu_stop_at_breakpoint(breakpoint)
        while True:
            for thread in stopped:
                coords = self.thread_coords(thread)
                if by_launch:
                    coords = (self.thread_grid(thread), coords)
                self.assertNotIn(
                    coords, seen, f"{thread.GetName()} stopped at {breakpoint} twice"
                )
                seen.add(coords)
                if check:
                    check(thread)
            if len(seen) >= count:
                return seen
            stopped = self.continue_gpu_until_breakpoint(breakpoint)

    def step_over_gpu_thread(
        self, thread: lldb.SBThread, expected_line: int, timeout_seconds: int = 30
    ) -> None:
        """Step `thread` over its source line, as `next` does, and wait for
        the GPU to stop. The step must complete as assert_gpu_step_complete
        checks."""
        step = self.start_gpu_step_over(thread)
        self.wait_for_gpu_step(step, timeout_seconds)
        self.assert_gpu_step_complete(thread, step, expected_line)

    def step_into_gpu_thread(
        self, thread: lldb.SBThread, expected_line: int, timeout_seconds: int = 30
    ) -> None:
        """Step `thread` through its source line and into the functions it
        calls, as `step` does, and wait for the GPU to stop. The step must
        complete as assert_gpu_step_complete checks."""
        step = self.start_gpu_step_into(thread)
        self.wait_for_gpu_step(step, timeout_seconds)
        self.assert_gpu_step_complete(thread, step, expected_line)

    def step_out_gpu_thread(
        self, thread: lldb.SBThread, expected_line: int, timeout_seconds: int = 30
    ) -> None:
        """Step out of the current frame and check the caller's source line."""
        step = self._start_gpu_line_step(thread, "stepping out from")
        error = lldb.SBError()
        thread.StepOut(error)
        self.assertSuccess(error, step)
        self.wait_for_gpu_step(step, timeout_seconds)
        self.assert_gpu_step_complete(thread, step, expected_line)

    def start_gpu_step_over(self, thread: lldb.SBThread) -> str:
        """Start a step of `thread` over its source line, as
        step_over_gpu_thread does, without waiting for the GPU to stop: for a
        step that ends some other way than by completing, or that the caller
        checks in its own way. Return a description of the step for failure
        messages."""
        step = self._start_gpu_line_step(thread, "stepping over")
        error = lldb.SBError()
        thread.StepOver(lldb.eOnlyDuringStepping, error)
        self.assertSuccess(error, step)
        return step

    def start_gpu_step_into(self, thread: lldb.SBThread) -> str:
        """Start a step of `thread` into its source line, as
        step_into_gpu_thread does, without waiting for the GPU to stop, as
        start_gpu_step_over does."""
        step = self._start_gpu_line_step(thread, "stepping into")
        error = lldb.SBError()
        thread.StepInto(
            None, lldb.LLDB_INVALID_LINE_NUMBER, error, lldb.eOnlyDuringStepping
        )
        self.assertSuccess(error, step)
        return step

    def _start_gpu_line_step(self, thread: lldb.SBThread, how: str) -> str:
        """Return a description of a step that `thread` starts `how`, for
        failure messages."""
        step = f"{thread.GetName()} {how} line "
        step += str(thread.frame[0].GetLineEntry().GetLine())
        # A step in synchronous mode would wait for the stop and take its
        # event, which the caller's wait expects.
        self.setAsync(True)
        return step

    def wait_for_gpu_step(self, step: str, timeout_seconds: int = 30) -> None:
        """Wait for the GPU to stop after the step that `step` describes, as
        start_gpu_step_over and start_gpu_step_into return it."""
        try:
            self.wait_for_gpu_to_stop(timeout_seconds)
        except self.failureException as failure:
            raise self.failureException(f"{step}: {failure}") from None

    def assert_gpu_step_complete(
        self, thread: lldb.SBThread, step: str, expected_line: int
    ) -> None:
        """The source-level step of `thread` that `step` describes must have
        completed with `thread` at `expected_line`."""
        self.assertStopReason(
            thread.GetStopReason(),
            lldb.eStopReasonPlanComplete,
            f"stop reason of {step}",
        )
        self.assertEqual(
            thread.frame[0].GetLineEntry().GetLine(),
            expected_line,
            f"line of {step}",
        )

    def assert_selected_gpu_thread(self, thread: lldb.SBThread, when: str) -> None:
        """`thread` must be the selected thread of the GPU process `when`."""
        selected = self.gpu_process.GetSelectedThread()
        self.assertTrue(selected.IsValid(), f"a selected GPU thread {when}")
        self.assertEqual(
            self.thread_coords(selected),
            self.thread_coords(thread),
            f"the selected GPU thread {when} is {selected.GetName()}",
        )

    def step_gpu_instruction(
        self,
        thread: lldb.SBThread,
        *,
        step_over: bool = False,
        stop_reason: int = lldb.eStopReasonPlanComplete,
        timeout_seconds: int = 30,
    ) -> None:
        """Step `thread` by one instruction, as `stepi` does, or as `nexti`
        does with `step_over`, and wait for the GPU to stop. `thread` must
        stop for `stop_reason`."""
        step = self.start_gpu_instruction_step(thread, step_over=step_over)
        try:
            self.wait_for_gpu_to_stop(timeout_seconds)
        except self.failureException as failure:
            raise self.failureException(f"{step}: {failure}") from None
        self.assertStopReason(
            thread.GetStopReason(), stop_reason, f"stop reason of {step}"
        )

    def start_gpu_instruction_step(
        self, thread: lldb.SBThread, *, step_over: bool = False
    ) -> str:
        """Start a step of `thread` by one instruction, as
        step_gpu_instruction does, without waiting for the GPU to stop: for a
        step that ends some other way than by completing. Return a
        description of the step for failure messages."""
        step = f"{thread.GetName()} stepping from {thread.frame[0].GetPC():#x}"
        # A step in synchronous mode would wait for the stop and take its
        # event, which the caller's wait expects.
        self.setAsync(True)
        error = lldb.SBError()
        thread.StepInstruction(step_over, error)
        self.assertSuccess(error, step)
        return step

    def warp_threads(self, thread: lldb.SBThread) -> List[lldb.SBThread]:
        """Return the GPU threads in the warp of `thread`, `thread` included."""
        warp = self.thread_physical_coords(thread)[:3]
        return [
            t
            for t in self.gpu_process.threads
            if self.thread_physical_coords(t)[:3] == warp
        ]

    def assert_frame_at(
        self, frame: lldb.SBFrame, function: str, source: str, marker: str
    ) -> None:
        """`frame` must be in `function`, at the line of `source` that contains
        `marker`."""
        self.assertEqual(frame.GetFunctionName(), function, f"function of {frame}")
        line_entry = frame.GetLineEntry()
        self.assertEqual(
            line_entry.GetFileSpec().GetFilename(), source, f"source file of {frame}"
        )
        self.assertEqual(
            line_entry.GetLine(),
            line_number(source, marker),
            f"line of {frame}, which should be the line marked {marker!r}",
        )

    def assert_after_prologue(self, frame: lldb.SBFrame) -> None:
        """`frame` must be at the first instruction after the prologue of its
        function, where a `step` into the function stops."""
        function = frame.GetFunction()
        self.assertTrue(function.IsValid(), f"function of {frame}")
        start = function.GetStartAddress().GetLoadAddress(self.gpu_target)
        prologue = function.GetPrologueByteSize()
        self.assertGreater(prologue, 0, f"prologue of {function.GetName()}")
        self.assertEqual(
            frame.GetPC(),
            start + prologue,
            f"PC of {frame}, which should be {prologue:#x} bytes into "
            f"{function.GetName()} at {start:#x}",
        )

    def read_vec3_register(self, frame: lldb.SBFrame, name: str) -> List[int]:
        """Read a 3-component (dim3/uint3) vector register as [x, y, z]."""
        reg = frame.FindRegister(name)
        self.assertTrue(reg.IsValid(), f"{name} should be a valid register")
        data = reg.GetData()
        vals = []
        for i in range(3):
            err = lldb.SBError()
            vals.append(data.GetUnsignedInt32(err, i * 4))
            self.assertTrue(
                err.Success(), f"reading {name}[{i}] failed: {err.GetCString()}"
            )
        return vals

    def read_register(self, frame: lldb.SBFrame, name: str) -> int:
        """Return the value of the register `name` in `frame`; fail if there
        is no such register or lldb cannot read it."""
        what = f"{name} in {self._describe_frame(frame)}"
        register = frame.FindRegister(name)
        self.assertTrue(register.IsValid(), f"no register {what}")
        self.assertSuccess(register.GetError(), f"reading {what}")
        return register.GetValueAsUnsigned()

    def write_register(self, thread: lldb.SBThread, name: str, value: int) -> None:
        """Set the register `name` of a GPU thread to `value` with `register
        write`, and check that lldb reads `value` back. The command needs the
        GPU target and the thread selected, and they stay selected."""
        self.dbg.SetSelectedTarget(self.gpu_target)
        self.gpu_process.SetSelectedThread(thread)
        self.runCmd(f"register write {name} {value:#x}")
        self.assertEqual(
            self.read_register(thread.GetFrameAtIndex(0), name),
            value,
            f"{name} of {thread.GetName()} after writing it",
        )

    @staticmethod
    def _describe_frame(frame: lldb.SBFrame) -> str:
        """Name `frame` for a failure message: its index, its function, and its
        thread, whose name gives a GPU thread's CUDA coordinates."""
        thread = frame.GetThread()
        thread_name = thread.GetName() or f"thread #{thread.GetIndexID()}"
        return (
            f"frame #{frame.GetFrameID()} ({frame.GetFunctionName()}) of {thread_name}"
        )

    def read_int_variable(self, frame: lldb.SBFrame, path: str) -> int:
        """Read the integer variable, or member or element of one, at `path`
        in `frame`, as `frame variable` does; fail if lldb cannot read it. To
        check one value, use assert_int_variable."""
        value = frame.GetValueForVariablePath(path)
        self.assertSuccess(
            value.GetError(), f"reading {path} in {self._describe_frame(frame)}"
        )
        return value.GetValueAsSigned()

    def assert_int_variable(
        self, frame: lldb.SBFrame, path: str, expected: int
    ) -> None:
        """The integer variable, or member or element of one, at `path` in
        `frame` must have the value `expected`. A failure names the variable,
        the frame and its thread."""
        self.assertEqual(
            self.read_int_variable(frame, path),
            expected,
            f"{path} in {self._describe_frame(frame)}",
        )

    def value_as_float(self, value: lldb.SBValue, what: str) -> float:
        """Return the number in `value`, a float or a double, which `what`
        names in a failure message."""
        self.assertIn(
            value.GetType().GetCanonicalType().GetBasicType(),
            (lldb.eBasicTypeFloat, lldb.eBasicTypeDouble),
            f"{what} is a float or a double, not {value.GetTypeName()}",
        )
        error = lldb.SBError()
        data = value.GetData()
        if value.GetByteSize() == 4:
            number = data.GetFloat(error, 0)
        else:
            number = data.GetDouble(error, 0)
        self.assertSuccess(error, f"reading {what}")
        return number

    def read_float_variable(self, frame: lldb.SBFrame, path: str) -> float:
        """Read the floating-point variable, or member or element of one, at
        `path` in `frame`, as `frame variable` does; fail if lldb cannot read
        it. To check one value, use assert_float_variable."""
        what = f"{path} in {self._describe_frame(frame)}"
        value = frame.GetValueForVariablePath(path)
        self.assertSuccess(value.GetError(), f"reading {what}")
        return self.value_as_float(value, what)

    def assert_float_variable(
        self, frame: lldb.SBFrame, path: str, expected: float, places: int = 6
    ) -> None:
        """The floating-point variable, or member or element of one, at `path`
        in `frame` must be `expected`, to `places` decimal places. A failure
        names the variable, the frame and its thread."""
        self.assertAlmostEqual(
            self.read_float_variable(frame, path),
            expected,
            places=places,
            msg=f"{path} in {self._describe_frame(frame)}",
        )

    def evaluate_expression(self, frame: lldb.SBFrame, expression: str) -> lldb.SBValue:
        """Evaluate `expression` in `frame`, as `expr` does, and return its
        value; fail, naming the expression, the frame and its thread, if lldb
        cannot evaluate it."""
        value = frame.EvaluateExpression(expression)
        self.assertSuccess(
            value.GetError(),
            f"evaluating {expression} in {self._describe_frame(frame)}",
        )
        return value

    def expr_roundtrip(self, frame: lldb.SBFrame, name: str, new_value: int) -> None:
        """Assign `new_value` to the integer variable `name` in `frame` with an
        expression, and check with another expression that the variable holds
        it. The variable must hold another value before."""
        before = self.evaluate_expression(frame, name).GetValueAsUnsigned()
        self.assertNotEqual(
            before, new_value, f"{name} already holds {new_value:#x} before the write"
        )
        self.evaluate_expression(frame, f"{name} = {new_value:#x}")
        after = self.evaluate_expression(frame, name).GetValueAsUnsigned()
        self.assertEqual(after, new_value, f"{name} after assigning it")

    def collect_errors(self) -> Callable[[], List[str]]:
        """Collect the errors that lldb reports outside a command from now
        on, such as a breakpoint condition that it cannot evaluate, and return
        a function that returns them, oldest first. From now on lldb prints
        none of these errors, so check them: the ones the test never asked
        for are printed when it ends, so that an unrelated error, such as a
        lost connection, is not lost with them.

        lldb prints an error that nothing listens for in the test's output. A
        condition that fails in every thread of a kernel prints an error for
        each thread at each stop: thousands of lines, which bury the failure
        when lit shows the output."""
        return self._collect_diagnostics(lldb.SBDebugger.eBroadcastBitError, "errors")

    def collect_warnings(self) -> Callable[[], List[str]]:
        """Collect the warnings that lldb reports from now on, such as the one
        for a core file that was cut off, and return a function that returns
        them, oldest first. As with collect_errors, lldb prints none of these
        warnings from now on, and the ones the test never asked for are
        printed when it ends."""
        return self._collect_diagnostics(
            lldb.SBDebugger.eBroadcastBitWarning, "warnings"
        )

    def _collect_diagnostics(
        self, event_bit: int, kind: str
    ) -> Callable[[], List[str]]:
        """Collect the messages of the diagnostics that the debugger
        broadcasts with `event_bit` from now on, and return a function that
        returns them, oldest first. lldb prints a diagnostic only while
        nothing listens for it, so the messages that the test never asked for
        are printed when it ends. `kind` names them there."""
        broadcaster = self.dbg.GetBroadcaster()
        listener = lldbutil.start_listening_from(broadcaster, event_bit)
        messages: List[str] = []
        checked = 0

        def collected() -> List[str]:
            nonlocal checked
            event = lldb.SBEvent()
            while listener.GetNextEventForBroadcaster(broadcaster, event):
                diagnostic = lldb.SBDebugger.GetDiagnosticFromEvent(event)
                messages.append(
                    diagnostic.GetValueForKey("message").GetStringValue(4096)
                )
            checked = len(messages)
            return messages

        def print_unchecked() -> None:
            first = checked
            unchecked = collected()[first:]
            if unchecked:
                limit = 20
                print(
                    f"{len(unchecked)} {kind} lldb reported that the test did not "
                    f"check, the first {min(limit, len(unchecked))}:\n"
                    + "\n".join(unchecked[:limit])
                )

        self.addTearDownHook(print_unchecked)
        return collected

    def packet_history(self, process: lldb.SBProcess) -> List[str]:
        """Return the lines of `process plugin packet history` for `process`,
        the CPU's or the GPU's: the GDB remote packets lldb has exchanged with
        that process's lldb-server, oldest first, one `history[N]` entry per
        packet. lldb keeps the last 512 packets of each process, so compare
        two listings taken close together: the later one begins with the
        earlier one unless it wrapped. There is no SB API for this; the
        command needs the process's target selected, and the selection is
        restored."""
        selected = self.dbg.GetSelectedTarget()
        self.dbg.SetSelectedTarget(process.GetTarget())
        try:
            self.runCmd("process plugin packet history")
        finally:
            self.dbg.SetSelectedTarget(selected)
        return self.res.GetOutput().splitlines()

    def gpu_packets_sent_during(self, action: Callable[[], Any]) -> List[str]:
        """Run `action` and return the `send packet:` lines added to the GPU
        process's packet history while it ran, oldest first."""
        before = self.packet_history(self.gpu_process)
        action()
        after = self.packet_history(self.gpu_process)
        self.assertEqual(
            after[: len(before)], before, "the packet history must not have wrapped"
        )
        return [line for line in after[len(before) :] if "send packet:" in line]

    def send_gpu_packet(self, packet: str) -> str:
        """Send the GDB remote packet `packet` to the GPU's lldb-server, as
        `process plugin packet send` does, and return the response. lldb does
        not interpret a packet sent this way, so it learns nothing from what
        the packet changes on the device. There is no SB API for this; the
        command needs the GPU target selected, and the selection is
        restored."""
        selected = self.dbg.GetSelectedTarget()
        self.dbg.SetSelectedTarget(self.gpu_target)
        try:
            self.runCmd(f"process plugin packet send '{packet}'")
        finally:
            self.dbg.SetSelectedTarget(selected)
        prefix = "response: "
        for line in self.res.GetOutput().splitlines():
            if line.startswith(prefix):
                return line[len(prefix) :]
        self.fail(f"no response to {packet!r} in:\n{self.res.GetOutput()}")

    def register_info(self, name: str) -> Tuple[int, Dict[str, str]]:
        """Return what the GPU's lldb-server says of the register `name`: its
        number, which is the one in `p` and `P` packets and in the registers
        of a jThreadsInfo reply, and the fields of its qRegisterInfo reply,
        such as `bitsize`."""
        for number in itertools.count():
            info = self.send_gpu_packet(f"qRegisterInfo{number:x}")
            # Past its last register lldb-server replies with an error. No
            # reply at all comes back empty: lldb-server is gone.
            self.assertTrue(
                info and not info.startswith("E"),
                f"lldb-server lists no register {name}: {info!r} for register {number}",
            )
            fields = dict(field.split(":", 1) for field in info.split(";") if field)
            if fields.get("name") == name:
                return number, fields

    def write_register_behind_lldb(
        self, thread: lldb.SBThread, name: str, value: int
    ) -> None:
        """Set the register `name` of a GPU thread to `value` on the device
        with a raw P packet, and check with a raw p packet that the device
        holds it. lldb interprets neither: its register cache and the values
        it computed from the register keep what they held. Use it to check
        what makes lldb read them again."""
        number, fields = self.register_info(name)
        little_endian = self.gpu_process.GetByteOrder() == lldb.eByteOrderLittle
        data = value.to_bytes(
            int(fields["bitsize"]) // 8, "little" if little_endian else "big"
        )
        suffix = f";thread:{thread.GetThreadID():x};"
        self.assertEqual(
            self.send_gpu_packet(f"P{number:x}={data.hex()}{suffix}"),
            "OK",
            f"writing {name} of {thread.GetName()} with a P packet",
        )
        self.assertEqual(
            self.send_gpu_packet(f"p{number:x}{suffix}"),
            data.hex(),
            f"{name} of {thread.GetName()} after writing it with a P packet",
        )

    def packets_sent(self, command: str, name: str) -> List[str]:
        """Run `command` and return the payloads of the gdb-remote packets
        that lldb sent while it ran, to the CPU's lldb-server and the GPU's
        alike, oldest first. Their log stays in the test's build directory as
        `<name>.packets.log`.

        A log channel writes to one file. When dotest's --channel option logs
        gdb-remote, the packets `command` sends go to this log instead of
        dotest's, which gets the channel back afterwards."""
        log_path = self.getBuildArtifact(f"{name}.packets.log")
        self.runCmd(f'log enable -f "{log_path}" gdb-remote packets')
        try:
            self.runCmd(command)
        finally:
            self.runCmd("log disable gdb-remote packets")
            # Enable what dotest did (enableLogChannelsForCurrentTest), but
            # append to its log.
            host_log = f"{self.getLogBasenameForCurrentTest()}-host.log"
            for channel in lldbtest_config.channels:
                if channel.split(" ", 1)[0] == "gdb-remote":
                    self.runCmd(f'log enable -Tpn -a -f "{host_log}" {channel}')
        with open(log_path, errors="replace") as log:
            # Logging the first packet also dumps the packet history, as
            # "history[N]" rows; those packets were sent earlier.
            return [
                match[1]
                for line in log
                if "history[" not in line
                and (match := re.search(r"send packet: \$([^#]*)#", line))
            ]

    def assert_asks_only_about(
        self,
        command: str,
        packets: Sequence[str],
        threads: Set[int],
        register: Optional[str] = None,
    ) -> None:
        """Fail if a command asked lldb-server about threads it should not
        have. `packets` are the packets the command sent, as `packets_sent`
        returns them; `command` only names it in the failure message.

        No packet may request a thread's extended info. A register read is
        allowed only for a thread whose ID is in `threads` and, if `register`
        is given, only of the register with that name."""
        extended_info = [
            packet for packet in packets if packet.startswith("jThreadExtendedInfo")
        ]
        self.assertEqual(
            len(extended_info),
            0,
            f"`{command}` sent jThreadExtendedInfo, such as {extended_info[:2]}",
        )
        number = None if register is None else self.register_info(register)[0]
        others = [
            packet
            for packet in packets
            if (match := re.match(r"p([0-9a-f]+);thread:([0-9a-f]+);", packet))
            and (
                int(match[2], 16) not in threads
                or (number is not None and int(match[1], 16) != number)
            )
        ]
        self.assertEqual(
            len(others), 0, f"`{command}` sent register reads such as {others[:2]}"
        )

    def read_gpu_memory(
        self,
        address: int,
        space: str,
        size: int,
        thread: Optional[lldb.SBThread] = None,
    ) -> bytes:
        """Read `size` bytes at `address` in the GPU address space named
        `space`, such as "global", "shared" or "generic", as `memory read -p
        <space>` does. lldb asks lldb-server for them on every read. A shared,
        local or generic address means different memory to different blocks
        or threads: pass the `thread` to read it for."""
        error = lldb.SBError()
        space_id = self.gpu_process.GetAddressSpaceID(space, error)
        self.assertSuccess(error, f"the {space} address space")
        if thread is None:
            location = lldb.SBProcessAddress(address, space_id)
        else:
            self.assertTrue(thread.IsValid(), f"the thread to read {space} memory for")
            location = lldb.SBProcessAddress(address, space_id, thread)
        data = self.gpu_process.ReadMemory(location, size, error)
        self.assertSuccess(
            error, f"reading {size} bytes of {space} memory at {address:#x}"
        )
        return data

    def variable_address(self, frame: lldb.SBFrame, path: str) -> int:
        """Return the address of the variable, or member or element of one, at
        `path` in `frame`, in the variable's own address space; fail if it has
        none, as a variable that lives in a register has none."""
        what = f"{path} in {self._describe_frame(frame)}"
        value = frame.GetValueForVariablePath(path)
        self.assertSuccess(value.GetError(), f"finding {what}")
        address = value.GetLoadAddress()
        self.assertNotEqual(
            address, lldb.LLDB_INVALID_ADDRESS, f"{what} has no address"
        )
        return address

    def memory_roundtrip(
        self,
        address: int,
        space: str,
        initial_value: int,
        new_value: int,
        thread: Optional[lldb.SBThread] = None,
        size: int = 4,
    ) -> None:
        """The `size`-byte integer at `address` in the GPU address space named
        `space` must be `initial_value`. Set it to `new_value` with `memory
        write -p <space>`, and check that lldb reads `new_value` back. Pass
        the `thread` where read_gpu_memory needs one. The command writes for
        the selected thread, so the GPU target and `thread` become selected,
        and stay selected. It is a command because the SB API cannot write to
        an address space yet."""
        little = self.gpu_process.GetByteOrder() == lldb.eByteOrderLittle
        what = f"the {size} bytes of {space} memory at {address:#x}"

        def read() -> int:
            data = self.read_gpu_memory(address, space, size, thread)
            return int.from_bytes(data, "little" if little else "big")

        self.assertEqual(read(), initial_value, f"{what} before the write")
        self.dbg.SetSelectedTarget(self.gpu_target)
        if thread is not None:
            self.gpu_process.SetSelectedThread(thread)
        self.runCmd(f"memory write -p {space} -s {size} {address:#x} {new_value:#x}")
        self.assertEqual(read(), new_value, f"{what} after the write")

    def select_gpu_thread(
        self,
        blockidx: Optional[Sequence[int]] = None,
        threadidx: Optional[Sequence[int]] = None,
    ) -> lldb.SBThread:
        """Select a GPU thread by its CUDA block index and thread index, as
        `thread select --blockidx --threadidx` does, and return it. Each index
        is one to three coordinates, x first, and a coordinate left out
        matches any. Without `blockidx`, the thread is in the block of the
        selected thread; without `threadidx`, it has the selected thread's
        thread index. The GPU target becomes the selected target, as after the
        command."""
        self.assertTrue(blockidx or threadidx, "select_gpu_thread needs an index")
        command = "thread select"
        if blockidx:
            command += " --blockidx " + ",".join(str(i) for i in blockidx)
        if threadidx:
            command += " --threadidx " + ",".join(str(i) for i in threadidx)
        self.dbg.SetSelectedTarget(self.gpu_target)
        self.runCmd(command)
        selected = self.gpu_process.GetSelectedThread()
        for wanted, actual, what in zip(
            (blockidx, threadidx), self.thread_coords(selected), ("block", "thread")
        ):
            if wanted:
                self.assertEqual(
                    actual[: len(wanted)],
                    tuple(wanted),
                    f"{what} index of the thread `{command}` selected",
                )
        return selected

    def thread_info_json(self, thread: lldb.SBThread) -> Dict[str, Any]:
        """Return the entire document printed by thread info --json for this thread."""
        selected = self.dbg.GetSelectedTarget()
        self.dbg.SetSelectedTarget(thread.GetProcess().GetTarget())
        try:
            self.runCmd(f"thread info --json {thread.GetIndexID()}")
            output = self.res.GetOutput()
        finally:
            self.dbg.SetSelectedTarget(selected)
        start = output.find("{")
        self.assertNotEqual(start, -1, output)
        return json.loads(output[start:])

    def _thread_info_int(self, thread: lldb.SBThread, path: str) -> int:
        """Return the integer at `path`, such as "cuda.lane", in what
        lldb-server reports for a GPU thread."""
        stream = lldb.SBStream()
        self.assertTrue(
            thread.GetInfoItemByPathAsString(path, stream),
            f"{thread.GetName()} has no {path}",
        )
        # The SB API writes integers in hex, as "0x1f". Base 0 reads that and a
        # decimal alike, instead of misreading a decimal as hex.
        return int(stream.GetData(), 0)

    def thread_coords(self, thread: lldb.SBThread) -> ThreadCoords:
        """Return a GPU thread's (blockIdx, threadIdx), each as (x, y, z), from
        the CUDA coordinates lldb-server reports for it. Tell threads apart by
        these, not by their names, which are for display."""
        block = tuple(
            self._thread_info_int(thread, f"cuda.block_idx.{axis}") for axis in "xyz"
        )
        index = tuple(
            self._thread_info_int(thread, f"cuda.thread_idx.{axis}") for axis in "xyz"
        )
        return block, index

    def thread_grid(self, thread: lldb.SBThread) -> ThreadGrid:
        """Return the launch that a GPU thread belongs to, as lldb-server
        reports it: its CUDA context and its grid ID. Block and thread indices
        repeat across launches, so tell the threads of kernels that run at the
        same time apart by this too. A grid ID is unique only within a device,
        so compare it together with the context."""
        return tuple(
            self._thread_info_int(thread, f"cuda.{item}")
            for item in ("context_id", "grid_id")
        )

    def thread_physical_coords(
        self, thread: lldb.SBThread
    ) -> Tuple[int, int, int, int]:
        """Return where a GPU thread runs, as lldb-server reports it: its
        device, its SM, its warp on that SM and its lane in the warp. CUDA
        fixes a thread's warp and lane in its block by the thread's index, but
        not which of the SM's warps runs that warp, and a warp can move to
        another during execution (the PTX ISA says so of %warpid): compare
        SMs and warps only within one stop."""
        return tuple(
            self._thread_info_int(thread, f"cuda.{item}")
            for item in ("device", "sm", "warp", "lane")
        )
