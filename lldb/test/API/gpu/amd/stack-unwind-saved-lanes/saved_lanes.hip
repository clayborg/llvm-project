#include <cstdio>
#include <hip/hip_runtime.h>

__device__ __noinline__ int leaf(int x) {
  return x + 1; // GPU BREAKPOINT
}

// Overwrites v40 in the active lanes. The call frame information then
// describes the caller's v40 as the lanes that were active on entry, from
// where they were saved, and the other lanes, from v40 itself.
__device__ __noinline__ int clobber(int x) {
  asm volatile("v_mov_b32 v40, -1" ::: "v40");
  return leaf(x) + 2;
}

// Each rec() frame saves its return address and its caller's frame pointer in
// lanes of v40.
__device__ __noinline__ int rec(int n) {
  if (n == 0)
    return clobber(n);
  return rec(n - 1) + 1;
}

__global__ void saved_lanes_kernel(int *out) { out[threadIdx.x] = rec(3); }

int main() {
  int *d_out;
  if (hipMalloc(&d_out, sizeof(int)) != hipSuccess)
    return 1;
  saved_lanes_kernel<<<1, 1>>>(d_out);
  if (hipDeviceSynchronize() != hipSuccess)
    return 2;
  int out = 0;
  if (hipMemcpy(&out, d_out, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess)
    return 3;
  printf("out = %d\n", out);
  return out == 6 ? 0 : 4;
}
