#include <hip/hip_runtime.h>
#include <stdio.h>

// The buffer elements that the tests watch. A GPU watchpoint can cover more
// bytes than requested, so they are far apart.
#define WRITTEN 0
#define LANE5 1024
#define LANES 2048
#define AFTER 3072
#define BUF_SIZE (AFTER + 1)

__device__ int g_counter = 0;
// Next to each other, so that one GPU watchpoint block covers both.
__device__ int g_a = 0;
__device__ int g_b = 0;

__global__ void watch_kernel(int *buf) {
  // Memory that GPU watchpoints can't watch: private memory, local memory, and
  // the same memory through generic pointers.
  int lane = threadIdx.x;
  __shared__ int s_val;
  [[maybe_unused]] int *p_lane = &lane;
  [[maybe_unused]] int *p_shared = &s_val;
  if (threadIdx.x == 0) {
    buf[WRITTEN] = 10; // break here
    atomicAdd(&g_counter, 1);
    g_b = 7;
    buf[WRITTEN] += 20;
  }
  // Only lane 5 writes.
  if (threadIdx.x == 5)
    buf[LANE5] = 55;
  // Every lane writes its own element.
  buf[LANES + threadIdx.x] = threadIdx.x;
  buf[AFTER] = 1; // break after the writes
}

int main() {
  int *buf = nullptr;
  if (hipMalloc(&buf, BUF_SIZE * sizeof(int)) != hipSuccess)
    return 1;
  if (hipMemset(buf, 0, BUF_SIZE * sizeof(int)) != hipSuccess)
    return 1;
  watch_kernel<<<1, 64>>>(buf);
  if (hipDeviceSynchronize() != hipSuccess)
    return 1;
  int written = 0;
  if (hipMemcpy(&written, buf + WRITTEN, sizeof(int), hipMemcpyDeviceToHost) !=
      hipSuccess)
    return 1;
  printf("buf[WRITTEN] = %d\n", written);
  return hipFree(buf) == hipSuccess ? 0 : 1;
}
