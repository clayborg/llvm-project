#include <hip/hip_runtime.h>

__device__ __noinline__ int leaf(int value) {
  return value * 3; // ODD LANE BREAKPOINT
}

__device__ __noinline__ int nested(int value) { return leaf(value) + 1; }

__device__ __noinline__ int add_offset(int value) {
  return value + 37; // RETURN TO LINE ZERO
}

__global__ void line_zero_kernel(int *out) {
  int lane = threadIdx.x;
  int value = lane;
  // Model compiler-generated code between the return and the next source line.
  if (lane & 1)
#line 0
    value = add_offset(lane);
#line 21
  out[lane] = value; // AFTER LINE ZERO
}

__global__ void step_out_kernel(int *out) {
  int lane = threadIdx.x;
  int value = lane;
  if (lane % 2)
    value = leaf(value); // ODD LANE CALL
  else
    value += 3; // EVEN LANE
  if (lane % 2) // SECOND BRANCH
    value = nested(value);
  else
    value += 5;      // EVEN AGAIN
  out[lane] = value; // STORE
}

int main() {
  int *out;
  if (hipMalloc(&out, 2 * sizeof(int)) != hipSuccess)
    return 1;
  line_zero_kernel<<<1, 2>>>(out);
  step_out_kernel<<<1, 2>>>(out);
  if (hipDeviceSynchronize() != hipSuccess)
    return 1;
  return hipFree(out) == hipSuccess ? 0 : 1;
}
