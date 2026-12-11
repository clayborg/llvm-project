#include <cstdio>
#include <hip/hip_runtime.h>

// Each recursive call saves its caller's frame pointer in a VGPR lane, which
// the CFI describes with DW_OP_LLVM_offset_uconst.
__device__ __noinline__ int rec(int n) {
  if (n == 0)
    return 100; // GPU BREAKPOINT
  return rec(n - 1) + 1;
}

__global__ void rec_kernel(int *out) { out[threadIdx.x] = rec(11); }

int main() {
  int *d_out;
  if (hipMalloc(&d_out, sizeof(int)) != hipSuccess)
    return 1;
  rec_kernel<<<1, 1>>>(d_out);
  if (hipDeviceSynchronize() != hipSuccess)
    return 2;
  int out = 0;
  if (hipMemcpy(&out, d_out, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess)
    return 3;
  printf("out = %d\n", out);
  return out == 111 ? 0 : 4;
}
