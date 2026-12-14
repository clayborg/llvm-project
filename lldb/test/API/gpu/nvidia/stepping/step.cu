#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <thread>

// The odd threads of the warp run eight instructions in a row while the even
// threads, which take the other path, wait for them.
__global__ void Counted(volatile unsigned *output) {
  unsigned value = threadIdx.x;
  if ((threadIdx.x & 1) != 0) {
    asm volatile("add.u32 %0, %0, 1;\n" // counted instructions
                 "add.u32 %0, %0, 1;\n"
                 "add.u32 %0, %0, 1;\n"
                 "add.u32 %0, %0, 1;\n"
                 "add.u32 %0, %0, 1;\n"
                 "add.u32 %0, %0, 1;\n"
                 "add.u32 %0, %0, 1;\n"
                 "add.u32 %0, %0, 1;\n"
                 : "+r"(value));
  } else {
    value += 2;
    output[threadIdx.x] = value; // observable before reconvergence
  }
  output[threadIdx.x] = value;
}

// The two halves of the warp synchronize from different instructions.
__global__ void WarpSync(unsigned *output) {
  unsigned lane = threadIdx.x;
  if (lane & 1) {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); // first warp sync
    output[lane] = 1;
  } else {
    output[lane] = 2;
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
  }
}

// The second warp reaches the barrier only once `*release` is set, so a step
// of the first warp over the barrier waits until then.
__global__ void Held(unsigned *output, volatile unsigned *release) {
  if (threadIdx.x >= 32)
    while (*release == 0) {
    }
  output[threadIdx.x] = threadIdx.x; // before barrier
  __syncthreads();
  output[threadIdx.x] += 1; // after barrier
}

// Once `*release` is set, the second warp runs into two traps on its way to
// the barrier. The line after the second trap is for a breakpoint.
__global__ void Trapped(unsigned *output, volatile unsigned *release) {
  if (threadIdx.x >= 32) {
    while (*release == 0) {
    }
    asm volatile("brkpt;");
    output[threadIdx.x] = 1;
    asm volatile("brkpt;");
    output[threadIdx.x] = 2; // after second trap
  }
  output[threadIdx.x] += threadIdx.x; // before trapped barrier
  __syncthreads();
  output[threadIdx.x] += 1; // after trapped barrier
}

__device__ __noinline__ unsigned Called(unsigned value) { // enter device call
  return value + 1;
}

// Two warps, so that a step of one has another to leave where it is.
__global__ void Calls(unsigned *output) {
  unsigned value = Called(threadIdx.x); // device call
  output[threadIdx.x] = value;          // after device call
}

// One warp whose odd and even lanes run separate multi-line branches before
// reconverging, with a device call first in the even branch.
__global__ void DivergentLines(unsigned *output) {
  unsigned value = threadIdx.x;
  if ((threadIdx.x & 1) != 0) {
    value += 1; // odd branch first
    value *= 3; // odd branch second
  } else {
    value = Called(value); // even branch call
    value += 10;           // even branch second
  }
  output[threadIdx.x] = value; // divergent reconvergence
}

// Two warps that diverge within each warp and reconverge at __syncthreads().
__global__ void DivergentBarrier(unsigned *output) {
  unsigned value = threadIdx.x;
  if ((threadIdx.x & 1) != 0)
    value += 1; // odd before barrier
  else
    value += 2;
  __syncthreads();             // divergent barrier
  output[threadIdx.x] = value; // after divergent barrier
}

// One thread faults once stepped into the branch.
__global__ void Fault(unsigned *output) {
  output[threadIdx.x] = 1; // before fault
  if (threadIdx.x == 5) {  // fault branch
    volatile unsigned *null_ptr = nullptr;
    *null_ptr = 1; // faulting store
  }
  output[threadIdx.x] = 2;
}

// A device function with a stack frame of its own: it indexes `local` with a
// value known only at run time, so `local` lives in local memory.
__device__ __noinline__ void Framed(unsigned *output, unsigned index) {
  unsigned local[2] = {index, index + 1}; // first line of framed callee
  output[index] = local[index & 1];       // last line of framed callee
} // end of framed callee

// The source-level steps of one warp. The kernel has a stack frame of its
// own, for the same reason as Framed, so each function it calls has a CFA
// below the kernel's. Each call is a statement of its own, so that a return
// lands on the line after it.
__global__ void SourceSteps(unsigned *output) {
  unsigned local[2] = {threadIdx.x, threadIdx.x};
  local[threadIdx.x & 1] += 1;                   // line without call
  Framed(output, local[threadIdx.x & 1]);        // framed call
  printf("thread %u\n", threadIdx.x);            // device printf
  output[threadIdx.x] += local[threadIdx.x & 1]; // after device printf
}

// A device function without locals that calls nothing, so that it needs no
// stack frame.
__device__ __noinline__ void Leaf(unsigned *output) {
  output[threadIdx.x] += 1; // first line of leaf callee
  output[threadIdx.x] += 2; // last line of leaf callee
} // end of leaf callee

// A kernel without locals, so that it has no stack frame either. A call
// leaves R1 as it was, so this kernel and Leaf have the same CFA.
__global__ void CallsLeaf(unsigned *output) {
  Leaf(output);             // leaf call
  output[threadIdx.x] += 4; // after leaf call
}

// Spins until `*flag` is at least `value`.
__device__ __noinline__ void WaitFor(volatile unsigned *flag, unsigned value) {
  while (*flag < value) {
  }
}

// The first warp steps over the line that waits for the other warp, and the
// second warp waits until `*release` is 1. Once released, the second warp runs
// the line that the first warp steps over, a line for a breakpoint, and a trap
// if `trap` is set, before it releases the first warp. The line that the first
// warp steps over calls nothing, so that a step of it resumes only the stepped
// thread while it runs to the branch of its loop. The other warp runs then too.
template <bool WaitAfterFault = false>
__global__ void OtherWarp(unsigned *output, volatile unsigned *release,
                          bool trap) {
  unsigned until = 2 - threadIdx.x / 32;
  if (threadIdx.x >= 32)
    WaitFor(release, 1);
  // clang-format off
  while (*release < until) {} // wait for the other warp
  // clang-format on
  if (threadIdx.x >= 32) {             // after the wait
    output[threadIdx.x] = threadIdx.x; // other warp released
    if (WaitAfterFault) {
      // Fault reporting can lag the store. Keep this warp active and leave
      // the first warp waiting for a release value that neither warp writes.
      WaitFor(release, 2);
      return;
    }
    if (trap)
      __trap(); // other warp trap
    *release = 2;
  }
  output[threadIdx.x] += 1; // after waiting for the other warp
}

// The debugger releases warp 1 after warp 0 stops at the shared call.
// Warp 0 can return from that call only after warp 1 passes it.
__global__ void SharedBreakpoint(volatile unsigned *release) {
  unsigned warp = threadIdx.x / 32;
  if (warp == 1)
    WaitFor(release, 1);
  // A runtime-indexed local gives the caller a distinct stack frame.
  volatile unsigned until[] = {2, 1};
  WaitFor(release, until[warp]); // shared call
  if (threadIdx.x == 32)         // after shared call
    *release = 2;
}

// Each warp waits for its own phase. Both the kernel and the callee index
// local arrays at runtime so the debugger can distinguish their stack frames.
enum : unsigned { Waiting, SecondWarpPassed, HostAcknowledged, Failed };

__device__ __noinline__ void WaitForHost(unsigned *phase, unsigned warp) {
  volatile unsigned until[] = {HostAcknowledged, Waiting};
  while (__nv_atomic_load_n(phase, __NV_ATOMIC_ACQUIRE,
                            __NV_THREAD_SCOPE_SYSTEM) < until[warp]) {
  }
}

__global__ void HostResume(unsigned *phase, volatile unsigned *release) {
  unsigned warp = threadIdx.x / 32;
  volatile unsigned start[] = {0, 1};
  WaitFor(release, start[warp]);
  WaitForHost(phase, warp); // step over host wait
  if (threadIdx.x == 32)    // after host wait
    __nv_atomic_store_n(phase, SecondWarpPassed, __NV_ATOMIC_RELEASE,
                        __NV_THREAD_SCOPE_SYSTEM);
}

static bool RunHostResume(unsigned *release) {
  unsigned *host_phase = nullptr, *device_phase = nullptr;
  if (cudaHostAlloc(&host_phase, sizeof(*host_phase), cudaHostAllocMapped) !=
      cudaSuccess)
    return false;
  if (cudaHostGetDevicePointer(&device_phase, host_phase, 0) != cudaSuccess) {
    cudaFreeHost(host_phase);
    return false;
  }
  *host_phase = Waiting;
  // A separate thread can acknowledge the GPU even with a blocking launch.
  std::thread host([&] {
    unsigned phase;
    do {
      std::this_thread::yield();
      phase = __atomic_load_n(host_phase, __ATOMIC_ACQUIRE);
    } while (phase < SecondWarpPassed);
    if (phase == SecondWarpPassed) {
      puts("host acknowledged the second warp");
      __atomic_store_n(host_phase, HostAcknowledged, __ATOMIC_RELEASE);
    }
  });
  HostResume<<<1, 64>>>(device_phase, release);
  bool success = cudaGetLastError() == cudaSuccess &&
                 cudaDeviceSynchronize() == cudaSuccess;
  if (!success)
    __atomic_store_n(host_phase, Failed, __ATOMIC_RELEASE);
  host.join();
  return cudaFreeHost(host_phase) == cudaSuccess && success;
}

// Run the kernel that the argument names.
int main(int argc, char **argv) {
  unsigned *output = nullptr;
  // One element per thread and a release flag for the two-warp kernels.
  const size_t size = 65 * sizeof(*output);
  if (argc != 2 || cudaMalloc(&output, size) != cudaSuccess ||
      cudaMemset(output, 0, size) != cudaSuccess)
    return 1;
  const char *kernel = argv[1]; // before kernel launch
  if (strcmp(kernel, "count") == 0)
    Counted<<<1, 32>>>(output);
  else if (strcmp(kernel, "call") == 0)
    Calls<<<1, 64>>>(output);
  else if (strcmp(kernel, "dbarrier") == 0)
    DivergentBarrier<<<1, 64>>>(output);
  else if (strcmp(kernel, "diverge") == 0)
    DivergentLines<<<1, 32>>>(output);
  else if (strcmp(kernel, "fault") == 0) {
    Fault<<<1, 32>>>(output);
    cudaDeviceSynchronize();
    return 0;
  } else if (strcmp(kernel, "warp") == 0)
    WarpSync<<<1, 32>>>(output);
  else if (strcmp(kernel, "held") == 0)
    Held<<<1, 64>>>(output, output + 64);
  else if (strcmp(kernel, "trap") == 0)
    Trapped<<<1, 64>>>(output, output + 64);
  else if (strcmp(kernel, "source") == 0)
    SourceSteps<<<1, 32>>>(output);
  else if (strcmp(kernel, "leaf") == 0)
    CallsLeaf<<<1, 32>>>(output);
  else if (strcmp(kernel, "shared-breakpoint") == 0)
    SharedBreakpoint<<<1, 64>>>(output + 64);
  else if (strcmp(kernel, "host-resume") == 0) {
    if (!RunHostResume(output + 64))
      return 1;
  } else if (strcmp(kernel, "other") == 0)
    OtherWarp<<<1, 64>>>(output, output + 64, false);
  else if (strcmp(kernel, "other-trap") == 0)
    OtherWarp<<<1, 64>>>(output, output + 64, true);
  else if (strcmp(kernel, "other-warp-mmu-fault") == 0)
    // The null output makes the second warp fault. The release flag stays
    // in valid device memory so the first warp can keep waiting.
    OtherWarp<true><<<1, 64>>>(nullptr, output + 64, false);
  else
    return 1;
  if (cudaDeviceSynchronize() != cudaSuccess)
    return 1;
  return cudaFree(output) == cudaSuccess ? 0 : 1; // before host exit
}
