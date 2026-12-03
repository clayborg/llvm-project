#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>

__global__ void lifecycle_kernel(int *out) {
  int lane = threadIdx.x;
  int value = lane;
  if (lane % 2 == 0)
    value += 100; // GPU BREAKPOINT
  out[blockIdx.x * blockDim.x + lane] = value;
}

// A test attaches to this kernel while it spins and releases it by setting
// g_release.
__device__ int g_release = 0;

__global__ void spin_kernel(int *started) {
  *started = 1;
  __threadfence_system();
  volatile int *release = &g_release;
  while (*release == 0)
    ;
}

// Write the file under a temporary name, then rename it, so that the file is
// complete once it exists.
static void write_file(const char *path, const char *text) {
  char tmp[4096];
  snprintf(tmp, sizeof(tmp), "%s.tmp", path);
  FILE *file = fopen(tmp, "w");
  if (!file)
    return;
  fputs(text, file);
  fclose(file);
  rename(tmp, path);
}

// Write ready_path once the kernel spins, and result_path once it is released.
static int spin(const char *ready_path, const char *result_path) {
  int *started;
  if (hipHostMalloc(&started, sizeof(int), hipHostMallocCoherent) != hipSuccess)
    return 1;
  *started = 0;
  spin_kernel<<<1, 64>>>(started);
  while (!__atomic_load_n(started, __ATOMIC_ACQUIRE))
    usleep(1000);
  write_file(ready_path, "ready\n");
  if (hipDeviceSynchronize() != hipSuccess)
    return 2;
  write_file(result_path, "released\n");
  return 0;
}

// Return the exit status of the child process that runs the kernel.
static int wait_for_child(pid_t child) {
  int status = 0;
  if (child < 0 || waitpid(child, &status, 0) != child || !WIFEXITED(status))
    return 6;
  return WEXITSTATUS(status);
}

// Start the kernel. Returns the buffer that it writes, or nullptr.
static int *launch_kernel() {
  int *out;
  if (hipMalloc(&out, 128 * sizeof(int)) != hipSuccess)
    return nullptr;
  lifecycle_kernel<<<2, 64>>>(out);
  return out;
}

// Wait for the kernel, and check the values that it wrote.
static int finish_kernel(int *out) {
  if (hipDeviceSynchronize() != hipSuccess)
    return 2;
  int host[2] = {0, 0};
  if (hipMemcpy(host, out, sizeof(host), hipMemcpyDeviceToHost) != hipSuccess)
    return 3;
  printf("out[0]=%d out[1]=%d\n", host[0], host[1]);
  return host[0] == 100 && host[1] == 1 ? 0 : 4;
}

// A test sets g_fork once the kernel is stopped at its breakpoint, to let the
// program fork.
volatile int g_fork = 0;

// The child of a fork calls this before it execs, so that a test can stop it
// there.
extern "C" __attribute__((noinline)) void before_exec() { asm volatile(""); }

int main(int argc, char **argv) {
  if (argc > 3 && strcmp(argv[1], "spin") == 0)
    return spin(argv[2], argv[3]);
  // Load the code objects without running a kernel, then exec this program to
  // run the kernel.
  if (argc > 1 && strcmp(argv[1], "exec") == 0) {
    hipFuncAttributes attributes;
    if (hipFuncGetAttributes(&attributes, reinterpret_cast<const void *>(
                                              lifecycle_kernel)) != hipSuccess)
      return 1;
    execl("/proc/self/exe", argv[0], (char *)nullptr);
    return 5;
  }
  // Exec this program to run the kernel before using HIP, as a launcher does.
  if (argc > 1 && strcmp(argv[1], "launcher") == 0) {
    execl("/proc/self/exe", argv[0], (char *)nullptr);
    return 5;
  }
  // Run the kernel in a child process, which is the first to use HIP.
  if (argc > 1 && strcmp(argv[1], "fork") == 0) {
    pid_t child = fork();
    if (child != 0)
      return wait_for_child(child);
  }
  // Load the code objects without running a kernel, then fork or vfork. The
  // child exits, and the parent runs the kernel, then writes "ok" to the file
  // argv[2] if the kernel wrote the right values.
  if (argc > 2 &&
      (strcmp(argv[1], "forkrun") == 0 || strcmp(argv[1], "vforkrun") == 0)) {
    hipFuncAttributes attributes;
    if (hipFuncGetAttributes(&attributes, reinterpret_cast<const void *>(
                                              lifecycle_kernel)) != hipSuccess)
      return 1;
    pid_t child = strcmp(argv[1], "vforkrun") == 0 ? vfork() : fork();
    if (child == 0)
      _exit(0);
    int *out = launch_kernel();
    int result = out ? finish_kernel(out) : 1;
    write_file(argv[2], result == 0 ? "ok\n" : "failed\n");
    wait_for_child(child);
    return result;
  }
  int *out = launch_kernel();
  if (!out)
    return 1;
  // Fork or vfork while the kernel runs, once g_fork is set. The child execs
  // this program to run the kernel, and the parent waits for its kernel and
  // the child.
  if (argc > 1 && (strcmp(argv[1], "forkexec") == 0 ||
                   strcmp(argv[1], "vforkexec") == 0)) {
    while (!g_fork)
      usleep(1000);
    pid_t child;
    if (strcmp(argv[1], "vforkexec") == 0) {
      child = vfork();
      if (child == 0) {
        execl("/proc/self/exe", argv[0], (char *)nullptr);
        _exit(5);
      }
    } else {
      child = fork();
      if (child == 0) {
        before_exec();
        execl("/proc/self/exe", argv[0], (char *)nullptr);
        _exit(5);
      }
    }
    int result = finish_kernel(out);
    int child_result = wait_for_child(child);
    return result != 0 ? result : child_result;
  }
  return finish_kernel(out);
}
