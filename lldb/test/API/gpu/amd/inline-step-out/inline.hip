#include <hip/hip_runtime.h>

__device__ __forceinline__ float scale(float x, int lane) {
  float s = x * 1.5f + lane; // INLINE BREAKPOINT
  return s > 40.f ? s - 40.f : s;
}

__device__ __forceinline__ float accum(const float *in, int n, int lane) {
  float result = 0;
  for (int i = 0; i < n; ++i) {
    float value = scale(in[lane + i], lane);
    result += value;
  }
  return result;
}

__global__ void kernel(const float *in, float *out, int n) {
  int lane = threadIdx.x;
  float result = accum(in, n, lane);
  if (lane & 1)
    result = -result;
  out[lane] = result;
}

int main() {
  float *data;
  if (hipMalloc(&data, 12 * sizeof(float)) != hipSuccess)
    return 1;
  if (hipMemset(data, 0, 12 * sizeof(float)) != hipSuccess)
    return 1;
  kernel<<<1, 2>>>(data, data + 10, 8);
  if (hipDeviceSynchronize() != hipSuccess)
    return 1;
  return hipFree(data) == hipSuccess ? 0 : 1;
}
