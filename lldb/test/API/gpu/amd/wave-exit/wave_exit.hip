#include <hip/hip_runtime.h>

__global__ void exit_kernel() {
  // Make both waves resident before either reaches the last instruction.
  __syncthreads();
} // KERNEL END

int main() {
  int wave_size;
  if (hipDeviceGetAttribute(&wave_size, hipDeviceAttributeWarpSize, 0) !=
      hipSuccess)
    return 1;
  exit_kernel<<<1, 2 * wave_size>>>();
  return hipDeviceSynchronize() == hipSuccess ? 0 : 1;
}
