#include <hip/hip_runtime.h>

__global__ void spin_kernel(int *flag) {
  __hip_atomic_store(flag, 1, __ATOMIC_RELAXED, // SPIN BREAKPOINT
                     __HIP_MEMORY_SCOPE_SYSTEM);
  while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) ==
         1)
    __builtin_amdgcn_s_sleep(8);
} // SPIN END

extern "C" void launch_spin(int *flag, hipStream_t stream) {
  spin_kernel<<<1, 1, 0, stream>>>(flag);
}
