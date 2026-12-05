#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>

static void check(CUresult result, const char *call) {
  if (result != CUDA_SUCCESS) {
    printf("%s failed with %d\n", call, result);
    exit(1);
  }
}

#define CHECK(call) check(call, #call)

static CUfunction getFunction(CUmodule module, const char *kernel) {
  CUfunction function;
  CHECK(cuModuleGetFunction(&function, module, kernel));
  return function;
}

static void run(CUfunction function, int blocks = 1) {
  constexpr int thread_count = 4;
  CUdeviceptr data;
  CHECK(cuMemAlloc(&data, thread_count * sizeof(int)));
  void *args[] = {&data};
  CHECK(cuLaunchKernel(function, blocks, 1, 1, thread_count, 1, 1, 0, nullptr,
                       args, nullptr));
  CHECK(cuCtxSynchronize());
  CHECK(cuMemFree(data));
}

int main(int argc, char **argv) {
  CHECK(cuInit(0));
  CUdevice device;
  CHECK(cuDeviceGet(&device, 0));
  CUcontext context;
  CHECK(cuDevicePrimaryCtxRetain(&context, device));
  CHECK(cuCtxSetCurrent(context));
  const char *fatbin_file = "fatbin_kernel.fatbin";
  CUmodule fatbin;
  CHECK(cuModuleLoad(&fatbin, fatbin_file)); // breakpoint before loading
  if (argc > 1) {
    run(getFunction(fatbin, "conditional_trap"));
    if (std::strcmp(argv[1], "unload") == 0) {
      CHECK(cuModuleUnload(fatbin));
    } else {
      CHECK(cuDevicePrimaryCtxRelease(device));
      CHECK(cuDevicePrimaryCtxRetain(&context, device));
      CHECK(cuCtxSetCurrent(context));
    }
    CHECK(cuModuleLoad(&fatbin, fatbin_file));
    run(getFunction(fatbin, "conditional_trap"), 2);
  } else {
    CUmodule ptx;
    CHECK(cuModuleLoad(&ptx, "ptx_kernel.ptx"));
    CUfunction ptx_kernel = getFunction(ptx, "ptx_kernel");
    run(getFunction(fatbin, "fatbin_kernel"));
    CHECK(cuModuleUnload(fatbin));
    run(ptx_kernel);
  }
  CHECK(cuDevicePrimaryCtxRelease(device));
  return 0;
}
