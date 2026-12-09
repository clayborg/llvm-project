#include <cstdio>
#include <cuda_runtime.h>

__global__ void kernel(int *out) {
  out[threadIdx.x] = threadIdx.x * 2;
}

int main() {
  int *out = nullptr;
  cudaMallocManaged(&out, 4 * sizeof(int));
  kernel<<<1, 4>>>(out); // cpu breakpoint after CUDA starts
  cudaDeviceSynchronize();
  printf("%d\n", out[3]);
  cudaFree(out);
  return 0;
}
