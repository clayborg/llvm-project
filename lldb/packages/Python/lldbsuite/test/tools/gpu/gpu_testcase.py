import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.lldbtest import TestBase

# Triple substrings that identify GPU targets.
GPU_TRIPLE_PATTERNS = ("amdgcn", "r600", "nvptx", "mockgpu")

# Triple substrings that identify CPU targets.
CPU_TRIPLE_PATTERNS = ("x86_64", "aarch64", "arm")


def find_target_by_triple(debugger, patterns):
    """Find the first target whose triple contains one of the given patterns."""
    for i in range(debugger.GetNumTargets()):
        target = debugger.GetTargetAtIndex(i)
        triple = target.GetTriple()
        if any(p in triple for p in patterns):
            return target
    return None


class GpuTestCaseBase(TestBase):
    """
    Class that should be used by all GPU tests.
    """
    NO_DEBUG_INFO_TESTCASE = True

    def _find_target_by_triple(self, patterns):
        """Find the first target whose triple contains one of the given patterns."""
        return find_target_by_triple(self.dbg, patterns)

    @property
    def cpu_target(self):
        """Return the CPU target by searching for a CPU triple."""
        return self._find_target_by_triple(CPU_TRIPLE_PATTERNS)

    @property
    def gpu_target(self):
        """Return the GPU target by searching for a GPU triple, or else the
        target that is not the CPU target."""
        target = self._find_target_by_triple(GPU_TRIPLE_PATTERNS)
        if target:
            return target
        # The mock GPU's architecture is not one LLDB knows, so its server
        # reports no process triple, and its target gets the host's triple.
        cpu_target = self.cpu_target
        for i in range(self.dbg.GetNumTargets()):
            target = self.dbg.GetTargetAtIndex(i)
            if target != cpu_target:
                return target
        return None

    @property
    def cpu_process(self):
        """Return the CPU process."""
        target = self.cpu_target
        return target.GetProcess() if target else None

    @property
    def gpu_process(self):
        """Return the GPU process."""
        target = self.gpu_target
        return target.GetProcess() if target else None

    def select_cpu(self):
        """Select the CPU target."""
        self.dbg.SetSelectedTarget(self.cpu_target)

    def select_gpu(self):
        """Select the GPU target."""
        self.dbg.SetSelectedTarget(self.gpu_target)

    def assert_target_sync(self, process, initiator):
        """Exactly one thread should name the target that stopped the group."""
        self.assertState(process.GetState(), lldb.eStateStopped)
        synced = lldbutil.get_stopped_threads(process, lldb.eStopReasonTargetSync)
        self.assertEqual(len(synced), 1)
        self.assertEqual(
            synced[0].GetStopDescription(256),
            "target sync with target #%d" % self.dbg.GetIndexOfTarget(initiator),
        )
