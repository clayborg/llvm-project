#include <cstdio>

#include <cuda_runtime.h>

// Both kernels run kBlocks blocks of kThreadsPerBlock threads: the first in
// blocks of 32 x 1 threads, the second in blocks of 16 x 2. Block and thread
// index (0, 0, 0) occurs in both grids, and a thread given the other grid's
// block dimensions would report thread indices that its own grid lacks.
constexpr int kBlocks = 2;
constexpr int kThreadsPerBlock = 32;
constexpr int kThreads = kBlocks * kThreadsPerBlock;

// How long a kernel waits for the other one to start, in clock cycles: seconds
// at the clock rates of current GPUs. The wait ends when the GPU runs the
// launches one after the other, as with CUDA_LAUNCH_BLOCKING=1.
constexpr long long kWaitCycles = 10'000'000'000LL;

// Set by the first thread of each kernel once it runs.
__device__ volatile int g_started[2];

// Record that the kernel numbered `self` runs, then wait for the other kernel
// to run too. Return whether it did before the wait ran out.
__device__ int WaitForOtherKernel(int self) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0)
    g_started[self] = 1;
  long long start = clock64();
  while (!g_started[1 - self])
    if (clock64() - start > kWaitCycles)
      return 0;
  return 1;
}

// A thread of either kernel gets here only once the other kernel runs, unless
// the wait ran out, so the GPU stops here with both grids resident.
__device__ void BothKernelsRunning(int *out, int other_started) {
  int index =
      (blockIdx.x * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  out[index] = other_started; // breakpoint
}

__global__ void firstKernel(int *out) {
  BothKernelsRunning(out, WaitForOtherKernel(0));
}

__global__ void secondKernel(int *out) {
  BothKernelsRunning(out + kThreads, WaitForOtherKernel(1));
}

int main() {
  int *out = nullptr;
  cudaStream_t streams[2];
  if (cudaMalloc(&out, 2 * kThreads * sizeof(int)) != cudaSuccess ||
      cudaStreamCreateWithFlags(&streams[0], cudaStreamNonBlocking) !=
          cudaSuccess ||
      cudaStreamCreateWithFlags(&streams[1], cudaStreamNonBlocking) !=
          cudaSuccess) {
    fprintf(stderr, "CUDA setup failed\n");
    return 1;
  }

  // With lazy loading, CUDA loads a kernel at its first launch, which can
  // wait for the kernels already running, so load both before launching
  // either.
  cudaFuncAttributes attributes;
  if (cudaFuncGetAttributes(&attributes, firstKernel) != cudaSuccess ||
      cudaFuncGetAttributes(&attributes, secondKernel) != cudaSuccess) {
    fprintf(stderr, "loading the kernels failed\n");
    return 1;
  }

  // Separate non-blocking streams let the GPU run the kernels at the same
  // time.
  firstKernel<<<kBlocks, kThreadsPerBlock, 0, streams[0]>>>(out);
  secondKernel<<<kBlocks, dim3(kThreadsPerBlock / 2, 2), 0, streams[1]>>>(out);
  if (cudaDeviceSynchronize() != cudaSuccess) {
    fprintf(stderr, "the kernels failed\n");
    return 1;
  }

  int other_started[2 * kThreads];
  if (cudaMemcpy(other_started, out, sizeof(other_started),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    fprintf(stderr, "cudaMemcpy failed\n");
    return 1;
  }
  int overlapping = 0;
  for (int started : other_started)
    overlapping += started;
  printf("%d of %d threads ran while the other kernel ran\n", overlapping,
         2 * kThreads);
  return 0;
}
