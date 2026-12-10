#include <cuda_runtime.h>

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

// Run the kernel that the argument names.
int main(int argc, char **argv) {
  unsigned *output = nullptr;
  // An element for each thread, and one for the flag that releases Held or
  // Trapped.
  const size_t size = 65 * sizeof(*output);
  if (argc != 2 || cudaMalloc(&output, size) != cudaSuccess ||
      cudaMemset(output, 0, size) != cudaSuccess)
    return 1;
  if (argv[1][0] == 'c' && argv[1][1] == 'o') // before kernel launch
    Counted<<<1, 32>>>(output);
  else if (argv[1][0] == 'c')
    Calls<<<1, 64>>>(output);
  else if (argv[1][0] == 'd' && argv[1][1] == 'b')
    DivergentBarrier<<<1, 64>>>(output);
  else if (argv[1][0] == 'd')
    DivergentLines<<<1, 32>>>(output);
  else if (argv[1][0] == 'f') {
    Fault<<<1, 32>>>(output);
    cudaDeviceSynchronize();
    return 0;
  } else if (argv[1][0] == 'w')
    WarpSync<<<1, 32>>>(output);
  else if (argv[1][0] == 'h')
    Held<<<1, 64>>>(output, output + 64);
  else if (argv[1][0] == 't')
    Trapped<<<1, 64>>>(output, output + 64);
  else
    return 1;
  if (cudaDeviceSynchronize() != cudaSuccess)
    return 1;
  return cudaFree(output) == cudaSuccess ? 0 : 1; // before host exit
}
