#include <cstdio>

// Inlined into triple, which is not inlined into the kernel. A thread stopped
// here has triple's frame between this function's frame and the kernel's.
__device__ __forceinline__ int twice(int value) { return value * 2; }

__device__ __noinline__ int triple(int value) {
  int tripled = twice(value) + value;
  return tripled; // breakpoint in triple
}

struct Scaler {
  int factor;
  __device__ __noinline__ int scale(int value) const {
    int scaled = value * factor;
    return scaled; // breakpoint in scale
  }
};

__global__ void accumulate(int *totals) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int total = triple(index); // call of triple
  // An array is in local memory, not in registers.
  int steps[4] = {1, 2, 3, 4};
  for (int i = 0; i < 4; ++i)
    total += steps[i];
  totals[index] = total; // breakpoint in accumulate
}

__global__ void scale_all(int *scaled) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  // The object is in the thread's local memory, and scale reads it through
  // `this`.
  Scaler scaler = {2};
  scaled[index] = scaler.scale(index);
}

// File-scope device global (global address space). Visible to every thread.
__device__ int g_scalar = 0x11110000;

// File-scope constant memory (const address space).
__constant__ int c_scalar = 0x22220000;

// A device global in a namespace, which a user names with its namespace.
namespace physics {
__device__ int gravity = 9;
}

__device__ __forceinline__ void keep_alive(int v) {
  asm volatile("" : : "r"(v) : "memory");
}

__device__ __forceinline__ void keep_alive(double v) {
  asm volatile("" : : "d"(v) : "memory");
}

// What a thread of variables_kernel stores after its breakpoint.
struct Stored {
  int reg, shared, local, global, constant, param;
};

__global__ void variables_kernel(Stored *results, int param_scalar) {
  int reg_scalar = threadIdx.x + 0x1000;
  // A 64-bit variable is in two registers.
  double reg_double = threadIdx.x + 0.5;

  __shared__ int shared_scalar;
  if (threadIdx.x == 0)
    shared_scalar = 0x2000;

  volatile int local_scalar = threadIdx.x + 0x3000;

  __syncthreads();

  keep_alive(shared_scalar + local_scalar + g_scalar + c_scalar + param_scalar);
  keep_alive(reg_scalar); // gpu breakpoint
  // Used after the breakpoint, so that they are readable there. The store
  // shows whether the kernel sees a value written at the breakpoint.
  results[threadIdx.x] = {reg_scalar, shared_scalar, local_scalar,
                          g_scalar,   c_scalar,      param_scalar};
  keep_alive(reg_double);
}

int main() {
  const int blocks = 2, threads = 32, n = blocks * threads;
  int *totals;
  cudaMalloc(&totals, n * sizeof(int));
  accumulate<<<blocks, threads>>>(totals);
  cudaDeviceSynchronize();

  int host[n];
  cudaMemcpy(host, totals, sizeof(host), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (host[i] != 3 * i + 10)
      return 1;

  scale_all<<<blocks, threads>>>(totals);
  cudaDeviceSynchronize();
  cudaMemcpy(host, totals, sizeof(host), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (host[i] != 2 * i)
      return 2;
  cudaFree(totals);

  Stored *results;
  cudaMalloc(&results, threads * sizeof(Stored));
  variables_kernel<<<1, threads>>>(results, 0x5555); // before kernel launch
  cudaDeviceSynchronize();

  // Lane 0, which the test writes, and lane 1, which it leaves alone.
  Stored lanes[2];
  cudaMemcpy(lanes, results, sizeof(lanes), cudaMemcpyDeviceToHost);
  printf("reg_scalar: %#x %#x\n", lanes[0].reg, lanes[1].reg);
  printf("local_scalar: %#x %#x\n", lanes[0].local, lanes[1].local);
  // The rest are the same in every lane.
  printf("shared_scalar: %#x\n", lanes[0].shared);
  printf("g_scalar: %#x\n", lanes[0].global);
  printf("c_scalar: %#x\n", lanes[0].constant);
  printf("param_scalar: %#x\n", lanes[0].param);
  cudaFree(results);
  return 0;
}
