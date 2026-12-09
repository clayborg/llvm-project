import json
import re

import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.gpu.nvgpu_decorators import SM, skipUnlessNVGPU
from lldbsuite.test.tools.gpu.nvgpu_testcase import NVGPUTestCaseBase


class TestNVGPUThreads(NVGPUTestCaseBase):
    def _thread_info_json(self, thread):
        self.runCmd(f"thread info -j {thread.GetIndexID()}")
        output = self.res.GetOutput()
        json_start = output.find("{")
        self.assertNotEqual(json_start, -1, output)
        return json.loads(output[json_start:])["cuda"]

    def _assert_complete_coords(self, cuda):
        self.assertTrue(
            {
                "device",
                "sm",
                "warp",
                "lane",
                "context_id",
                "grid_id",
                "cluster_idx",
                "cluster_dim",
                "block_idx",
                "thread_idx",
                "is_active",
            }.issubset(cuda.keys()),
            cuda,
        )

    def _run_to_fault(self):
        """Run threads.cu to its kernel's fault. Return the IDs of the GPU
        threads that the exception stopped."""
        self.build()
        source = "threads.cu"
        self.run_to_cpu_line(source, "// before kernel launch")
        # Without this the program can exit while the GPU is at the fault.
        self.cpu_target.BreakpointCreateByLocation(
            lldb.SBFileSpec(source), line_number(source, "// breakpoint before exit")
        )
        self.continue_cpu_and_wait_for_gpu_to_stop()
        faulting = {
            thread.GetThreadID()
            for thread in self.gpu_process
            if thread.GetStopReason() == lldb.eStopReasonException
        }
        self.assertTrue(faulting)
        return faulting

    def test_thread_in_a_single_block(self):
        """Test that we can read all threads in a single block, and one of them has excepted."""
        self.killCPUOnTeardown()

        self.build()
        source = "threads.cu"
        cpu_bp_line: int = line_number(source, "// before kernel launch")
        exit_bp_line: int = line_number(source, "// breakpoint before exit")

        lldbutil.run_to_line_breakpoint(self, lldb.SBFileSpec(source), cpu_bp_line)
        self.cpu_target.BreakpointCreateByLocation(lldb.SBFileSpec(source), exit_bp_line)

        self.continue_cpu_and_wait_for_gpu_to_stop()

        self.select_gpu()

        self.assertEqual(len(self.gpu_process.threads), 512)

        thread_with_exception = self.find_thread_by_name("threadIdx(x=5 y=0 z=0)")
        self.assertEqual(thread_with_exception.GetStopReason(), lldb.eStopReasonException)
        cuda = self._thread_info_json(thread_with_exception)
        self._assert_complete_coords(cuda)
        self.assertEqual(cuda["block_idx"], {"x": 0, "y": 0, "z": 0})
        self.assertEqual(cuda["thread_idx"], {"x": 5, "y": 0, "z": 0})
        self.assertIs(cuda["is_active"], True)
        self.assertEqual(cuda["cluster_idx"], {"x": 0, "y": 0, "z": 0})
        self.assertEqual(cuda["cluster_dim"], {"x": 0, "y": 0, "z": 0})

        thread_without_exception = self.find_thread_by_name("threadIdx(x=511 y=0 z=0)")
        self.assertEqual(thread_without_exception.GetStopReason(), lldb.eStopReasonNone)

        # errorPC belongs to the warp, as in a core file. Every lane of the
        # faulting warp reads the fault address, including lane 4, which did
        # not take the faulting branch. A lane of another warp reads 0, not an
        # error.
        error_pc = thread_with_exception.frame[0].FindRegister("errorPC")
        self.assertSuccess(error_pc.GetError())
        fault_pc = error_pc.GetValueAsUnsigned()
        self.assertNotEqual(fault_pc, 0)
        same_warp = self.find_thread_by_name("threadIdx(x=4 y=0 z=0)")
        self.assertNotEqual(same_warp.GetStopReason(), lldb.eStopReasonException)
        error_pc = same_warp.frame[0].FindRegister("errorPC")
        self.assertSuccess(error_pc.GetError())
        self.assertEqual(error_pc.GetValueAsUnsigned(), fault_pc)
        error_pc = thread_without_exception.frame[0].FindRegister("errorPC")
        self.assertSuccess(error_pc.GetError())
        self.assertEqual(error_pc.GetValueAsUnsigned(), 0)
        cuda_without_exception = self._thread_info_json(thread_without_exception)
        self._assert_complete_coords(cuda_without_exception)
        self.assertEqual(
            cuda_without_exception["cluster_idx"], {"x": 0, "y": 0, "z": 0}
        )
        self.assertEqual(
            cuda_without_exception["cluster_dim"], {"x": 0, "y": 0, "z": 0}
        )

        self.addTearDownHook(
            lambda: self.runCmd("settings clear thread-format")
        )
        self.runCmd(
            "settings set thread-format "
            "'device=${thread.info.cuda.device%%02llu} "
            "lane=${thread.info.cuda.lane%%02llu} "
            "block.x=${thread.info.cuda.block_idx.x%%03llu} "
            "thread.x=${thread.info.cuda.thread_idx.x%%03llu} "
            "grid=${thread.info.cuda.grid_id%%llu}\\n'"
        )
        self.expect(
            "thread list -v",
            substrs=[
                f"device={cuda['device']:02d} lane={cuda['lane']:02d} "
                f"block.x=000 thread.x=005 grid={cuda['grid_id']}",
                f"device={cuda_without_exception['device']:02d} "
                f"lane={cuda_without_exception['lane']:02d} "
                "block.x=000 thread.x=511 "
                f"grid={cuda_without_exception['grid_id']}",
            ],
        )

    def _test_clustered_thread_coordinates(self, cluster_x):
        self.killCPUOnTeardown()

        source = "clustered_threads.cu"
        executable = f"clustered_threads_{cluster_x}.out"
        self.build(
            dictionary={
                "NVCC_SOURCES": source,
                "EXE": executable,
                "CFLAGS_EXTRAS": f"-DCLUSTER_X={cluster_x}",
            }
        )

        self.run_to_cpu_line(
            source, "// capability queried before cluster launch", executable
        )
        # Keep the host alive while we read the faulting threads' coordinates.
        self.cpu_target.BreakpointCreateByLocation(
            lldb.SBFileSpec(source), line_number(source, "// breakpoint before exit")
        )
        self.continue_cpu_and_wait_for_gpu_to_stop()
        self.select_gpu()

        for block in range(4):
            thread = self.find_thread_by_name(
                f"blockIdx(x={block} y=0 z=0) threadIdx(x=0 y=0 z=0)"
            )
            cuda = self._thread_info_json(thread)
            self._assert_complete_coords(cuda)
            self.assertEqual(cuda["block_idx"], {"x": block, "y": 0, "z": 0})
            self.assertEqual(cuda["thread_idx"], {"x": 0, "y": 0, "z": 0})
            self.assertEqual(
                cuda["cluster_idx"], {"x": block // cluster_x, "y": 0, "z": 0}
            )
            self.assertEqual(
                cuda["cluster_dim"], {"x": cluster_x, "y": 1, "z": 1}
            )

    # Thread-block clusters need sm_90 or newer.
    @skipUnlessNVGPU(SM(at_least=90))
    def test_clustered_thread_coordinates(self):
        """Test live transport of Hopper thread-block cluster coordinates."""
        self._test_clustered_thread_coordinates(2)

    @skipUnlessNVGPU(SM(at_least=90))
    def test_singleton_cluster_is_still_clustered(self):
        """An explicit 1x1x1 cluster must not look like a normal launch."""
        self._test_clustered_thread_coordinates(1)

    def test_thread_list_aggregation(self):
        """Test that `thread list` aggregates GPU threads by source line and that
        `-v` falls back to the legacy per-PC layout."""
        self.killCPUOnTeardown()

        self.build()
        source = "threads.cu"
        cpu_bp_line: int = line_number(source, "// before kernel launch")
        exit_bp_line: int = line_number(source, "// breakpoint before exit")

        lldbutil.run_to_line_breakpoint(self, lldb.SBFileSpec(source), cpu_bp_line)
        self.cpu_target.BreakpointCreateByLocation(lldb.SBFileSpec(source), exit_bp_line)

        self.continue_cpu_and_wait_for_gpu_to_stop()
        self.select_gpu()

        # Default (aggregated) mode: groups are summarized by source line, the
        # raw "pc=0x" prefix is suppressed in favor of "module`function at
        # file:line", and large thread counts are visible in the summary line.
        self.expect(
            "thread list",
            substrs=[
                "thread(s):",
                f"at {source}:",
            ],
            matching=True,
        )
        # Threads that no exception stopped are listed at their own PC and
        # aggregate by source line. They must never collapse onto a raw
        # "pc=0x" location, and no row may show "errorPC=0x0", which would
        # mean an errorPC of 0 was taken for a fault address.
        self.expect(
            "thread list", substrs=["pc=0x", "errorPC=0x0"], matching=False
        )

        # Verbose mode opts out of GPU-specific aggregation and renders one
        # row per thread, like `thread list` on a CPU target. Each row uses
        # the standard `thread #N: tid = ...` prefix and embeds the CUDA
        # coordinates in the thread name.
        self.expect(
            "thread list -v",
            substrs=["thread #", "tid = 0x", "name = 'blockIdx"],
            matching=True,
        )
        self.expect("thread list -v", substrs=["thread(s):"], matching=False)

        # --stop-reason exception (default rendering): filters down to threads
        # whose stop reason is a CUDA exception. The thread that dereferenced
        # 0x03 must still be there; threads from non-faulting warps are folded
        # into a trailing summary row.
        self.expect(
            "thread list -s exception",
            substrs=["thread(s):", "hidden by --stop-reason filter"],
            matching=True,
        )
        self.expect(
            "thread list -s exception",
            substrs=["threadIdx(x=511 y=0 z=0), stop reason"],
            matching=False,
        )

        # An unknown stop reason name is rejected at option-parsing time rather
        # than being treated as a free-form substring that silently matches
        # nothing. "SIGTRAP" is not one of the canonical stop reason names
        # produced by `thread list` (and accepted by
        # Thread::StopReasonFromString), so the command must error out.
        self.expect(
            "thread list -s SIGTRAP",
            error=True,
            substrs=["invalid stop reason 'SIGTRAP'"],
        )

        # Combining -v and --stop-reason: per-thread rendering, filtered to
        # threads matching the filter expression.
        self.expect(
            "thread list -v -s exception",
            substrs=["thread #"],
            matching=True,
        )

    def test_listing_and_selecting_send_no_per_thread_requests(self):
        """`thread list` and `thread select --blockidx --threadidx` read each
        thread's coordinates, and the errorPC of a thread stopped by an
        exception, from the values lldb-server sends with the stop, instead of
        asking lldb-server about each thread."""
        self._run_to_fault()
        self.select_gpu()

        # lldb-server sends errorPC with the stop for every faulting thread, so
        # `thread list` reads no register at all.
        command = "thread list"
        self.assert_asks_only_about(
            command, self.packets_sent(command, "thread-list"), set()
        )

        # Announcing the new selection reads the selected thread's frame.
        # Check which thread that is only after the command: thread_coords
        # asks lldb-server about the thread.
        command = "thread select --blockidx 0,0,0 --threadidx 511,0,0"
        packets = self.packets_sent(command, "thread-select")
        selected = self.gpu_process.GetSelectedThread()
        self.assertEqual(self.thread_coords(selected), ((0, 0, 0), (511, 0, 0)))
        self.assert_asks_only_about(command, packets, {selected.GetThreadID()})

    def test_error_pc_sent_only_for_threads_with_an_exception(self):
        """lldb-server sends errorPC with a stop only for the threads stopped
        by an exception. Most threads are not, and a value for each of them
        would grow the reply at every stop."""
        faulting = self._run_to_fault()
        # The reply names each thread's registers by number.
        error_pc = str(self.register_info("errorPC")[0])
        threads_info = json.loads(self.send_gpu_packet("jThreadsInfo"))
        self.assertEqual(
            {info["tid"] for info in threads_info if error_pc in info["registers"]},
            faulting,
        )

    def test_thread_list_aggregation_row_format(self):
        """Pin down the exact format of an aggregated `thread list` row on a
        GPU target. This complements `test_thread_list_aggregation` (which
        covers high-level switches: aggregation vs `-v`, `--stop-reason`
        filtering, the trailing summary row) by verifying the precise
        rendering produced by PlatformNVGPU::GetGPUThreadStatus.

        Each group is rendered as two lines:

            <prefix> N thread(s): blockIdx(...) threadIdx(...)[, stop reason = ...]
                <cubin>`<function> at <basename>:<line>

        where <prefix> is `*` for the group containing the selected thread
        and a space otherwise, and the `, stop reason = ...` suffix is only
        emitted for groups whose stop reason is valid and should be shown.

        The kernel launches `<<<1, 512>>>`, so blockIdx is single-valued
        in every dimension (exercises the `name=V` form of FormatDimSet)
        and threadIdx.{y,z} are also single-valued. The on-device control
        flow happens to produce all three threadIdx.x forms in the same
        output, so this test exercises every FormatDimSet branch:

          * single value `x=5`             -- the lone faulting thread,
          * contiguous range `x=[32...511]` -- the threads still at the
            store after the second `__syncthreads()`,
          * wildcard `x=*`                  -- a warp where the surviving
            lanes form a non-contiguous set after the divergent branch.
        """
        self.killCPUOnTeardown()

        self.build()
        source = "threads.cu"
        cpu_bp_line: int = line_number(source, "// before kernel launch")
        exit_bp_line: int = line_number(source, "// breakpoint before exit")

        lldbutil.run_to_line_breakpoint(self, lldb.SBFileSpec(source), cpu_bp_line)
        self.cpu_target.BreakpointCreateByLocation(lldb.SBFileSpec(source), exit_bp_line)

        self.continue_cpu_and_wait_for_gpu_to_stop()
        self.select_gpu()

        # Capture the aggregated output once and run all assertions against
        # it; re-running `thread list` per assertion would also re-resolve
        # symbols on the GPU target and slow the test down for no gain.
        self.runCmd("thread list")
        aggregated = self.res.GetOutput()

        # Header line schema. blockIdx is single-valued in every dimension
        # because the kernel launches one block. threadIdx.x is one of the
        # three FormatDimSet renderings (single value, contiguous range, or
        # wildcard). threadIdx.{y,z} are always single-valued.
        header_pattern = re.compile(
            r"^[* ] \d+ thread\(s\): "
            r"blockIdx\(x=0 y=0 z=0\) "
            r"threadIdx\(x=(?:\d+|\[\d+\.\.\.\d+\]|\*) y=0 z=0\)"
            r"(?:, stop reason = .+)?$",
            re.MULTILINE,
        )
        header_matches = header_pattern.findall(aggregated)
        self.assertGreater(
            len(header_matches),
            0,
            "No header lines matched the aggregated row schema in:\n"
            + aggregated,
        )

        # Exactly one row must be marked with `*` -- the group that owns the
        # selected thread.
        selected_marker_pattern = re.compile(
            r"^\* \d+ thread\(s\): blockIdx\(", re.MULTILINE
        )
        self.assertEqual(
            len(selected_marker_pattern.findall(aggregated)),
            1,
            "Expected exactly one `* N thread(s):` row in:\n" + aggregated,
        )

        # All three FormatDimSet branches must appear in this run.
        self.assertRegex(
            aggregated,
            r"threadIdx\(x=\d+ y=0 z=0\)",
            "Missing single-value threadIdx form",
        )
        self.assertRegex(
            aggregated,
            r"threadIdx\(x=\[\d+\.\.\.\d+\] y=0 z=0\)",
            "Missing contiguous-range threadIdx form",
        )
        self.assertRegex(
            aggregated,
            r"threadIdx\(x=\* y=0 z=0\)",
            "Missing wildcard threadIdx form",
        )

        # Location-line schema (LineAndFunction tier): module name,
        # backtick, demangled function (which includes the parameter list
        # for CUDA kernels), " at ", source basename (never a full path),
        # colon, line number.
        self.assertRegex(
            aggregated,
            r"`setAndCopyKernel\(.*\) at threads\.cu:\d+",
            "Missing module`function-with-args at file:line location line",
        )
        # Defensive check: the basename rendering must not regress to
        # printing the absolute path.
        self.assertNotRegex(
            aggregated,
            r"at /.*/threads\.cu:",
            "Location line should print only the basename of the source file",
        )

        # The faulting thread (tid 5 reading 0x03) must show up as its own
        # group with a CUDA exception stop reason. This pins down the exact
        # combination of single-value threadIdx + stop reason rendering.
        self.assertRegex(
            aggregated,
            r"\d+ thread\(s\): blockIdx\(x=0 y=0 z=0\) "
            r"threadIdx\(x=5 y=0 z=0\), "
            r"stop reason = CUDA Exception",
            "Did not find the expected faulting-thread group",
        )

        # Aggregation must actually collapse threads. The 512 lanes should
        # be summarised in a handful of groups, never one row per lane.
        self.assertLess(
            aggregated.count(" thread(s): "),
            16,
            "Aggregated `thread list` produced too many rows for a 512-lane "
            "kernel:\n" + aggregated,
        )

        # `thread list -v` is the per-thread fallback. Confirm it does emit
        # one row per lane, so the aggregation above is a real reduction
        # rather than a coincidence of having few threads to begin with.
        self.runCmd("thread list -v")
        verbose = self.res.GetOutput()
        self.assertGreaterEqual(
            verbose.count("thread #"),
            512,
            "`thread list -v` should render one row per lane; got:\n" + verbose,
        )
