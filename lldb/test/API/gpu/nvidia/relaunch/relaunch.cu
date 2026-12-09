#include <cstdio>

#include <cuda_runtime.h>

constexpr int kThreads = 64;

__device__ void StoreIndex(int *out) {
  int index = threadIdx.y * blockDim.x + threadIdx.x;
  out[index] = index; // breakpoint
}

__global__ void indexKernel(int *out) { StoreIndex(out); }

int main() {
  int *out = nullptr;
  cudaStream_t stream;
  if (cudaMalloc(&out, kThreads * sizeof(int)) != cudaSuccess ||
      cudaStreamCreate(&stream) != cudaSuccess) {
    fprintf(stderr, "CUDA setup failed\n");
    return 1;
  }

  // A graph of one kernel, launched with one block of 64 x 1 threads, then
  // again with one block of 8 x 8. The driver can give a relaunched graph's
  // kernel the grid ID of its earlier launch.
  void *args[] = {&out};
  cudaKernelNodeParams params = {};
  params.func = reinterpret_cast<void *>(indexKernel);
  params.gridDim = dim3(1);
  params.blockDim = dim3(kThreads);
  params.kernelParams = args;
  cudaGraph_t graph;
  cudaGraphNode_t node;
  cudaGraphExec_t exec;
  if (cudaGraphCreate(&graph, 0) != cudaSuccess ||
      cudaGraphAddKernelNode(&node, graph, nullptr, 0, &params) !=
          cudaSuccess ||
      cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess ||
      cudaGraphLaunch(exec, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    fprintf(stderr, "the first launch failed\n");
    return 1;
  }

  params.blockDim = dim3(8, 8);
  if (cudaGraphExecKernelNodeSetParams(exec, node, &params) != cudaSuccess ||
      cudaGraphLaunch(exec, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    fprintf(stderr, "the second launch failed\n");
    return 1;
  }
  printf("both launches finished\n");
  return 0;
}
