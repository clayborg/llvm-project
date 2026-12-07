#include <cassert>
#include <cstdint>
#include <iostream>

// File-scope device global and constant memory, for global/const coverage.
__device__ int g_scalar = 0x11110000;
__constant__ int c_scalar = 0x22220000;

__global__ void fill_with_indices(int32_t *array, int param_scalar) {
  int tid = threadIdx.x;
  array[tid] = tid;

  // Shared and local memory populated with known, per-lane-distinct values so
  // the memory read/write tests have addressable data in those spaces.
  __shared__ int32_t s_array[256];
  s_array[tid] = tid + 0x2000;

  int32_t local_arr[8];
  for (int i = 0; i < 8; ++i)
    local_arr[i] = (tid << 8) | i;

  __syncthreads();

  // A clean point where every address space is live. Tests that want to poke
  // shared/local/param/global/const memory break here (before the fault below).
  int32_t sum = array[tid] + s_array[tid] + local_arr[tid & 7] + g_scalar +
                c_scalar + param_scalar;
  asm volatile("" : : "r"(sum) : "memory");

  if (tid == 5) { // memory breakpoint
    int fault_here = *(volatile int *)0x03;

    if (fault_here)
      printf("Fault here\n");
  }

  __syncthreads();
}

int main(void) {
  const int N = 1024;
  int32_t *d_arr;
  int32_t *h_arr = new int32_t[N];

  cudaMalloc(&d_arr, N * sizeof(int32_t));
  std::cout << "d_arr: " << d_arr << std::endl;

  // A buffer larger than one memory-read packet. Its pattern has a period of
  // 251 bytes, which no packet size is a multiple of, so a read that drops or
  // repeats a packet's worth of bytes does not match it.
  const size_t big_size = 1 << 20;
  uint8_t *d_big;
  uint8_t *h_big = new uint8_t[big_size];
  for (size_t i = 0; i < big_size; ++i)
    h_big[i] = i % 251;
  cudaMalloc(&d_big, big_size);
  cudaMemcpy(d_big, h_big, big_size, cudaMemcpyHostToDevice);
  delete[] h_big; // big buffer filled

  int threadsPerBlock = 256;
  int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
  fill_with_indices<<<blocksPerGrid, threadsPerBlock>>>(d_arr, 0x5555);

  cudaMemcpy(h_arr, d_arr, N * sizeof(int32_t), cudaMemcpyDeviceToHost);

  for (int i = 0; i < 10; ++i)
    std::cout << "h_arr[" << i << "] = " << h_arr[i] << std::endl;

  cudaFree(d_arr);
  cudaFree(d_big);
  delete[] h_arr;

  return 0; // breakpoint before exit
}
