#include <hip/hip_runtime.h>

extern "C" void launch_spin(int *flag, hipStream_t stream);
extern "C" void launch_release(int *flag, hipStream_t stream);

int main() {
  int *flag;
  hipStream_t spin_stream, release_stream;
  if (hipHostMalloc(&flag, sizeof(int), hipHostMallocMapped) != hipSuccess ||
      hipStreamCreateWithFlags(&spin_stream, hipStreamNonBlocking) !=
          hipSuccess ||
      hipStreamCreateWithFlags(&release_stream, hipStreamNonBlocking) !=
          hipSuccess)
    return 1;

  *flag = 0;
  launch_spin(flag, spin_stream);
  // Load the second code object only after the debugger resumes spin_kernel.
  while (__atomic_load_n(flag, __ATOMIC_RELAXED) == 0) {
  }
  launch_release(flag, release_stream);
  return hipDeviceSynchronize() == hipSuccess && *flag == 2 ? 0 : 1;
}
