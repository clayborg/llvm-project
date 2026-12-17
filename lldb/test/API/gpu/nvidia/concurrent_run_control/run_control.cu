#include <cstdio>

#include <cuda_runtime.h>

// The program launches RunControl twice, on separate streams, so that the two
// launches run at the same time: the stepped launch, whose threads the tests
// step, and the other launch. Each launch is one warp, the stepped launch in a
// block of 32 x 1 threads and the other in a block of 16 x 2, so that a thread
// given the other launch's block dimensions would report thread indices that
// its own launch lacks.
constexpr unsigned kThreads = 32;
enum Role : unsigned { Stepped, Other };

// How long a launch waits for the other one to start, in clock cycles: seconds
// at the clock rates of current GPUs. The wait ends when the GPU runs the
// launches one after the other, as with CUDA_LAUNCH_BLOCKING=1.
constexpr long long kWaitCycles = 10'000'000'000LL;

// Record that the launch `role` runs, then wait for the other launch to run
// too. Return whether it did before the wait ran out.
__device__ unsigned WaitForOtherLaunch(volatile unsigned *started,
                                       unsigned role) {
  if (threadIdx.x == 0 && threadIdx.y == 0)
    started[role] = 1;
  long long start = clock64();
  while (!started[1 - role])
    if (clock64() - start > kWaitCycles)
      return 0;
  return 1;
}

// Spins until `*flag` is at least `value`.
__device__ __noinline__ void WaitFor(volatile unsigned *flag, unsigned value) {
  while (*flag < value) {
  }
}

// A device function with a stack frame of its own: it indexes `local` with a
// value known only at run time, so `local` lives in local memory.
__device__ __noinline__ void Framed(unsigned *output, unsigned index,
                                    unsigned value) {
  unsigned local[2] = {value, value + 1}; // first line of framed callee
  output[index] = local[index & 1];       // last line of framed callee
}

// Once both launches run, the stepped launch calls Framed and waits until the
// other launch has run the line for its breakpoint. The other launch waits
// until the test sets `*release` to 1, runs that line, and sets `*release` to
// 2. The stepped launch's part has a stack frame of its own, for the same
// reason as Framed, so that Framed's CFA is below the kernel's. The call to
// Framed is a statement of its own, and the line after it is no loop, so that
// a return lands at the start of that line: nvcc can attribute the
// instruction that prepares a loop for reconvergence to the line before it.
__global__ void RunControl(unsigned role, unsigned *output,
                           volatile unsigned *started,
                           volatile unsigned *release) {
  unsigned index = threadIdx.y * blockDim.x + threadIdx.x;
  unsigned overlapped = WaitForOtherLaunch(started, role);
  output[role * kThreads + index] = overlapped; // both launches
  if (!overlapped)
    return;
  if (role == Stepped) {
    unsigned local[2] = {index, index};
    local[index & 1] += 1;                   // stepped launch
    Framed(output, index, local[index & 1]); // framed call
    output[index] += 1;                      // after framed call
    // clang-format off
    while (*release < 2) {} // wait for the other launch
    // clang-format on
    output[index] += 1; // after the wait
  } else {
    WaitFor(release, 1);
    output[kThreads + index] += 2; // other launch released
    *release = 2;
  }
}

int main() {
  // Each thread's output, then the flags that the launches share.
  constexpr size_t kSize = (2 * kThreads + 3) * sizeof(unsigned);
  unsigned *memory = nullptr;
  cudaStream_t streams[2];
  if (cudaMalloc(&memory, kSize) != cudaSuccess ||
      cudaMemset(memory, 0, kSize) != cudaSuccess ||
      // The memset runs on the legacy default stream, for which the
      // non-blocking streams of the launches do not wait.
      cudaDeviceSynchronize() != cudaSuccess ||
      cudaStreamCreateWithFlags(&streams[Stepped], cudaStreamNonBlocking) !=
          cudaSuccess ||
      cudaStreamCreateWithFlags(&streams[Other], cudaStreamNonBlocking) !=
          cudaSuccess) {
    fprintf(stderr, "CUDA setup failed\n");
    return 1;
  }
  unsigned *output = memory;
  unsigned *started = memory + 2 * kThreads;
  unsigned *release = started + 2;

  // With lazy loading, CUDA loads a kernel at its first launch, which can
  // wait for the kernels already running, so load it before launching it.
  cudaFuncAttributes attributes;
  if (cudaFuncGetAttributes(&attributes, RunControl) != cudaSuccess) {
    fprintf(stderr, "loading the kernel failed\n");
    return 1;
  }

  // Separate non-blocking streams let the GPU run the launches at the same
  // time.
  const dim3 other_block(kThreads / 2, 2); // before the launches
  RunControl<<<1, kThreads, 0, streams[Stepped]>>>(Stepped, output, started,
                                                   release);
  RunControl<<<1, other_block, 0, streams[Other]>>>(Other, output, started,
                                                    release);
  if (cudaDeviceSynchronize() != cudaSuccess) {
    fprintf(stderr, "the launches failed\n");
    return 1;
  }

  unsigned results[2 * kThreads];
  if (cudaMemcpy(results, output, sizeof(results), cudaMemcpyDeviceToHost) !=
      cudaSuccess) {
    fprintf(stderr, "cudaMemcpy failed\n");
    return 1;
  }
  // A stepped thread stores what Framed computes, index + 1 + (index & 1),
  // and adds 1 after the call and 1 after its wait. An other thread stores 1
  // for the overlap and adds 2 once released.
  unsigned finished[2] = {0, 0};
  for (unsigned index = 0; index < kThreads; ++index) {
    finished[Stepped] += results[index] == index + 3 + (index & 1);
    finished[Other] += results[kThreads + index] == 3;
  }
  printf("%u of %u stepped threads and %u of %u other threads finished\n",
         finished[Stepped], kThreads, finished[Other], kThreads);
  return 0;
}
