#include <hip/hip_runtime.h>
#include <stdio.h>

// Wait for the memory accesses before it, so that a watchpoint stop is
// reported before the next line runs.
#define WAIT_MEM asm volatile("s_waitcnt 0" ::: "memory")

// The buffer elements that the tests watch. A GPU watchpoint can cover more
// bytes than requested, so they are far apart.
#define WRITTEN 0
#define READ 1024
#define COPY 2048
#define LANES 3072
#define AFTER 4096
#define BUF_SIZE (AFTER + 1)

__device__ int g_counter = 0;

__global__ void watch_kernel(int *buf) {
  if (threadIdx.x == 0) {
    buf[WRITTEN] = 10; // break here
    WAIT_MEM;
    atomicAdd(&g_counter, 1);
    WAIT_MEM;
    buf[WRITTEN] += 20;
    WAIT_MEM;
    buf[COPY] = buf[READ] + 1;
    WAIT_MEM;
  }
  // Every lane writes its own element.
  buf[LANES + threadIdx.x] = threadIdx.x;
  WAIT_MEM;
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
