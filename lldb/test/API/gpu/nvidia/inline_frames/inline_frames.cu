// Four levels of forced inlining that end in a faulting store:
// kern -> outer -> middle -> inner -> leaf.

__device__ __forceinline__ void leaf(int *p, int i) {
  p[i] = i * 3; // faulting store
}

__device__ __forceinline__ void inner(int *p, int i) {
  leaf(p, i + 1); // call leaf
}

__device__ __forceinline__ void middle(int *p, int i) {
  inner(p, i * 2); // call inner
}

__device__ __forceinline__ void outer(int *p, int i) {
  middle(p, i + 7); // call middle
}

__global__ void kern(int *p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    outer(p, i); // call outer
}

int main() {
  int *p = nullptr;
  cudaMalloc(&p, 4096);
  // Far past the allocation, so the store faults.
  kern<<<2, 64>>>(p + (1 << 28), 128);
  cudaDeviceSynchronize();
  return 0;
}
