#include <cuda_runtime.h>

#include <cstdlib>

// Mapped host memory lets the two GPUs communicate without peer access.
struct Gates {
  int ready[2];
  int turn;
};

__global__ void pass(Gates *gates, int device) {
  int index = device + blockIdx.x;
  __nv_atomic_store_n(&gates->ready[index], 1, __NV_ATOMIC_RELEASE,
                      __NV_THREAD_SCOPE_SYSTEM);
  while (__nv_atomic_load_n(&gates->turn, __NV_ATOMIC_ACQUIRE,
                            __NV_THREAD_SCOPE_SYSTEM) != index) {
  }
  // The other warp cannot reach this line until the first runs past it.
  __nv_atomic_store_n(&gates->turn, index + 1, // shared breakpoint
                      __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_SYSTEM);
}

int main(int argc, char **argv) {
  const int devices = argc == 2 ? std::atoi(argv[1]) : 0;
  if (devices != 1 && devices != 2)
    return 1;
  Gates *host = nullptr;
  if (cudaHostAlloc(&host, sizeof(Gates),
                    cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
    return 1;
  *host = {{0, 0}, -1};

  // Initialize every context before launching any kernel.
  Gates *mapped[2];
  for (int device = 0; device < devices; ++device) {
    if (cudaSetDevice(device) != cudaSuccess ||
        cudaHostGetDevicePointer(&mapped[device], host, 0) != cudaSuccess)
      return 1;
  }

  // Two one-thread blocks on one GPU, or one block on each of two GPUs.
  for (int device = 0; device < devices; ++device) {
    if (cudaSetDevice(device) != cudaSuccess)
      return 1;
    pass<<<2 / devices, 1>>>(mapped[device], device);
    if (cudaGetLastError() != cudaSuccess)
      return 1;
  }

  while (!__atomic_load_n(&host->ready[0], __ATOMIC_ACQUIRE) ||
         !__atomic_load_n(&host->ready[1], __ATOMIC_ACQUIRE)) {
  }
  __atomic_store_n(&host->turn, 0, __ATOMIC_RELEASE); // both warps running

  for (int device = 0; device < devices; ++device)
    if (cudaSetDevice(device) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)
      return 1;
  int turn = __atomic_load_n(&host->turn, __ATOMIC_ACQUIRE);
  return turn == 2 && cudaFreeHost(host) == cudaSuccess ? 0 : 1;
}
