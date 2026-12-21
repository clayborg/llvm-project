// A kernel that runs until the host releases it, so that either side can stop
// while the other one runs.
#include <hip/hip_runtime.h>

__global__ void spin_kernel(volatile int *started, volatile int *release,
                            int *out) {
  out[threadIdx.x] = 1; // GPU BREAKPOINT
  if (threadIdx.x == 0)
    *started = 1;
  while (*release == 0) // GPU SPIN
    __builtin_amdgcn_s_sleep(8);
  out[threadIdx.x] = 2;
}

extern "C" __attribute__((noinline)) void host_breakpoint() {
  asm volatile("" ::: "memory");
}

int main() {
  int *started, *release, *out;
  if (hipHostMalloc((void **)&started, sizeof(int), hipHostMallocCoherent) !=
          hipSuccess ||
      hipHostMalloc((void **)&release, sizeof(int), hipHostMallocCoherent) !=
          hipSuccess ||
      hipMalloc(&out, 64 * sizeof(int)) != hipSuccess)
    return 1;
  *started = 0;
  *release = 0;
  spin_kernel<<<1, 64>>>(started, release, out);
  // Wait until the kernel runs, so that a host stop lands while it spins.
  while (__atomic_load_n(started, __ATOMIC_SEQ_CST) == 0)
    ;
  host_breakpoint();
  __atomic_store_n(release, 1, __ATOMIC_SEQ_CST);
  int result[64];
  if (hipDeviceSynchronize() != hipSuccess ||
      hipMemcpy(result, out, sizeof(result), hipMemcpyDeviceToHost) !=
          hipSuccess)
    return 1;
  return result[0] == 2 ? 0 : 2; // HOST AFTER KERNEL
}
