#include "attach.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <unistd.h>

__global__ void lifecycle_kernel(int *out) {
  int lane = threadIdx.x;
  int value = lane;
  if (lane % 2 == 0)
    value += 100; // GPU BREAKPOINT
  out[blockIdx.x * blockDim.x + lane] = value;
}

// The attach test attaches while this kernel spins, then sets g_release.
__device__ int g_release = 0;

__global__ void spin_kernel(int *started) {
  started[blockIdx.x] = 1;
  __threadfence_system();
  volatile int *release = &g_release;
  while (*release == 0)
    ;
}

static void touch(const char *path) {
  if (FILE *file = fopen(path, "w"))
    fclose(file);
}

// Create ready_path once every block spins, and done_path once the kernel ends.
static int spin(const char *ready_path, const char *done_path) {
  lldb_enable_attach();
  const int num_blocks = 4;
  int *started;
  if (hipHostMalloc(&started, num_blocks * sizeof(int),
                    hipHostMallocCoherent) != hipSuccess)
    return 1;
  memset(started, 0, num_blocks * sizeof(int));
  spin_kernel<<<num_blocks, 64>>>(started);
  for (int i = 0; i < num_blocks; ++i)
    while (!__atomic_load_n(&started[i], __ATOMIC_ACQUIRE))
      usleep(1000);
  touch(ready_path);
  if (hipDeviceSynchronize() != hipSuccess)
    return 2;
  touch(done_path);
  return 0;
}

int main(int argc, char **argv) {
  if (argc > 3 && strcmp(argv[1], "spin") == 0)
    return spin(argv[2], argv[3]);
  int *out;
  if (hipMalloc(&out, 128 * sizeof(int)) != hipSuccess)
    return 1;
  lifecycle_kernel<<<2, 64>>>(out);
  if (hipDeviceSynchronize() != hipSuccess)
    return 2;
  int host[2] = {0, 0};
  if (hipMemcpy(host, out, sizeof(host), hipMemcpyDeviceToHost) != hipSuccess)
    return 3;
  printf("out[0]=%d out[1]=%d\n", host[0], host[1]);
  return host[0] == 100 && host[1] == 1 ? 0 : 4;
}
