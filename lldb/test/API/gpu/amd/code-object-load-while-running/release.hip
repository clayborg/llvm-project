#include <hip/hip_runtime.h>

__global__ void release_kernel(int *flag) {
  __hip_atomic_store(flag, 2, __ATOMIC_RELAXED, // RELEASE BREAKPOINT
                     __HIP_MEMORY_SCOPE_SYSTEM);
}

extern "C" void launch_release(int *flag, hipStream_t stream) {
  release_kernel<<<1, 1, 0, stream>>>(flag);
}
