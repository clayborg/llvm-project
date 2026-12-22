#include <hip/hip_runtime.h>

__device__ __noinline__ int get_int(int lane) {
  return lane + 10; // INT RETURN
}

__device__ __noinline__ double get_double(int lane) {
  return lane + 0.5; // DOUBLE RETURN
}

__device__ __noinline__ float get_float(int lane) {
  return lane + 0.25f; // FLOAT RETURN
}

__device__ __noinline__ signed _BitInt(48) get_bitint(int lane) {
  return (1LL << 47) + lane; // BITINT RETURN
}

__global__ void return_value_kernel(int *out) {
  int lane = threadIdx.x;
  int sum = get_int(lane);
  sum += get_double(lane);
  sum += get_float(lane);
  sum += get_bitint(lane) < 0;
  out[lane] = sum;
}

int main() {
  int *out;
  if (hipMalloc(&out, 4 * sizeof(int)) != hipSuccess)
    return 1;
  return_value_kernel<<<1, 4>>>(out);
  if (hipDeviceSynchronize() != hipSuccess)
    return 1;
  return hipFree(out) == hipSuccess ? 0 : 1;
}
