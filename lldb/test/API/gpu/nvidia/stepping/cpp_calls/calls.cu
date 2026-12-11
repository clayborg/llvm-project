#include <cuda_runtime.h>

struct Operation {
  __device__ virtual int apply(int value) = 0;
};

struct Add : Operation {
  int bias;

  __device__ __noinline__ Add(int n) : bias(n) {}
  __device__ __noinline__ int apply(int value) override { return value + bias; }
};

// Keep the call through the base pointer separate from the construction site.
__device__ __noinline__ int Dispatch(Operation *op) {
  return op->apply(40); // virtual call
}

__device__ int result;

__global__ void Run() {
  Add add(2); // constructor call
  result = Dispatch(&add);
}

int main() {
  Run<<<1, 1>>>();
  int value = 0;
  if (cudaMemcpyFromSymbol(&value, result, sizeof(value)) != cudaSuccess)
    return 1;
  return value == 42 ? 0 : 1;
}
