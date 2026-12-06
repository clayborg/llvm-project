#include <unistd.h>

// The mock GPU plug-in connects its GPU target when this is called.
void gpu_initialize(void) {}

// The mock GPU plug-in sets a breakpoint here, and makes the GPU stop on its
// own once the GPU runs, as a GPU does at a breakpoint or an exception.
void gpu_stop_when_running(void) {}

// The mock GPU plug-in sets a breakpoint here, and makes the GPU stop to
// report new code objects once the GPU runs. The client loads them and
// resumes the GPU without stopping publicly.
void gpu_dyld_stop_when_running(void) {}

// The mock GPU plug-in sets a breakpoint here, and halts the native process
// once it runs, as a plug-in does when its GPU stops, unless the client's
// group stops peers.
void gpu_halt_native_process(void) {}

enum {
  // Go straight to the next host breakpoint.
  MODE_BREAKPOINT = 0,
  // Make the GPU stop while the host spins.
  MODE_GPU_STOPS = 1,
  // Spin until the test clears g_spin or interrupts the host.
  MODE_SPIN = 2,
  // Make the GPU stop while the host steps over a line that takes many
  // internal stops.
  MODE_STEP = 3,
  // Step over a line that takes many internal stops while the test
  // interrupts the GPU.
  MODE_STEP_INTERRUPT = 4,
  // Make the GPU stop for the dynamic loader while the host runs.
  MODE_GPU_DYLD_STOPS = 5,
  // Make the GPU stop for the dynamic loader while the host steps over a
  // line that takes many internal stops.
  MODE_STEP_DYLD = 6,
  // Call host_conditional_breakpoint(), where the test sets a breakpoint
  // whose condition is false.
  MODE_FALSE_CONDITION = 7,
  // Make the GPU stop, then run on to the next host breakpoint in 2 s.
  MODE_GPU_STOPS_BRIEFLY = 8,
  // Make the GPU stop every 20 calls of host_conditional_breakpoint().
  MODE_GPU_STOPS_DURING_CONDITIONS = 9,
  // Ask the plug-in to halt the host while the host runs.
  MODE_PLUGIN_HALTS = 10,
};
// The inferior waits on timers for the client and the plug-in, since the test
// can only change a global while the process is stopped.
enum {
  WAIT_STEP_US = 100 * 1000,
  // Time for the client to resume the GPU from a dynamic loader stop.
  DYLD_STOP_WAIT_STEPS = 5,
  // Time for the test to continue the GPU before the next host breakpoint.
  GPU_STOPS_BRIEFLY_WAIT_STEPS = 20,
  // Time for the plug-in, which checks every 100 ms, to halt the host.
  PLUGIN_HALT_WAIT_STEPS = 5,
  // How long MODE_SPIN and MODE_GPU_STOPS spin while g_spin is set.
  SPIN_WAIT_STEPS = 300,
};
volatile int g_mode = MODE_BREAKPOINT;
volatile int g_spin = 1;
volatile long g_sum = 0;

void host_breakpoint(void) {}

static void wait_steps(int steps) {
  for (int i = 0; i < steps; ++i)
    usleep(WAIT_STEP_US);
}
void host_conditional_breakpoint(void) {}

int main(void) {
  gpu_initialize();
  host_breakpoint();
  if (g_mode == MODE_GPU_STOPS)
    gpu_stop_when_running();
  if (g_mode == MODE_STEP) {
    // clang-format off
    gpu_stop_when_running(); for (long i = 0; i < 500; ++i) g_sum += i; // step over this line
    // clang-format on
    host_breakpoint(); // after the step
  }
  if (g_mode == MODE_STEP_INTERRUPT) {
    // clang-format off
    for (long i = 0; i < 3000; ++i) g_sum += i; // interrupt this step
    // clang-format on
    host_breakpoint();
  }
  if (g_mode == MODE_GPU_DYLD_STOPS) {
    gpu_dyld_stop_when_running();
    wait_steps(DYLD_STOP_WAIT_STEPS);
  }
  if (g_mode == MODE_STEP_DYLD) {
    // clang-format off
    gpu_dyld_stop_when_running(); for (long i = 0; i < 1000; ++i) g_sum += i; // step over the dyld stop
    // clang-format on
    host_breakpoint(); // after the dyld step
  }
  if (g_mode == MODE_FALSE_CONDITION)
    host_conditional_breakpoint();
  if (g_mode == MODE_GPU_STOPS_BRIEFLY) {
    gpu_stop_when_running();
    wait_steps(GPU_STOPS_BRIEFLY_WAIT_STEPS);
  }
  if (g_mode == MODE_GPU_STOPS_DURING_CONDITIONS) {
    for (int i = 1; i < 1000; ++i) {
      if (i % 20 == 0)
        gpu_stop_when_running();
      host_conditional_breakpoint();
    }
  }
  if (g_mode == MODE_PLUGIN_HALTS) {
    gpu_halt_native_process();
    wait_steps(PLUGIN_HALT_WAIT_STEPS);
  }
  if (g_mode == MODE_GPU_STOPS || g_mode == MODE_SPIN)
    for (int i = 0; i < SPIN_WAIT_STEPS && g_spin; ++i)
      usleep(WAIT_STEP_US);
  host_breakpoint(); // second host breakpoint
  host_breakpoint();
  return 0;
}
