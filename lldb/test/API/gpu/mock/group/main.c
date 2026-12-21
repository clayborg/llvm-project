#include <unistd.h>

// The mock GPU plug-in connects its GPU when this is called.
void gpu_initialize(void) {}
// The plug-in makes the GPU stop on its own once it runs.
void gpu_stop_when_running(void) {}

enum {
  MODE_BREAKPOINT = 0,      // Go straight to the next host breakpoint.
  MODE_GPU_STOPS = 1,       // The GPU stops while the host spins.
  MODE_SPIN = 2,            // Spin until g_spin is cleared or interrupted.
  MODE_FALSE_CONDITION = 3, // Call host_conditional_breakpoint() once.
};
// The test can only change globals while the process is stopped, so the
// inferior waits on timers for the client and the plug-in.
enum {
  WAIT_STEP_US = 100 * 1000,
  SPIN_WAIT_STEPS = 300, // How long the spin modes spin.
};
volatile int g_mode = MODE_BREAKPOINT;
volatile int g_spin = 1;
volatile long g_sum = 0;

void host_breakpoint(void) {}

void host_conditional_breakpoint(void) {}

int main(void) {
  gpu_initialize();
  host_breakpoint();
  if (g_mode == MODE_GPU_STOPS)
    gpu_stop_when_running();
  if (g_mode == MODE_FALSE_CONDITION)
    host_conditional_breakpoint();
  if (g_mode == MODE_GPU_STOPS || g_mode == MODE_SPIN)
    for (int i = 0; i < SPIN_WAIT_STEPS && g_spin; ++i)
      usleep(WAIT_STEP_US);
  host_breakpoint(); // second host breakpoint
  host_breakpoint();
  return 0;
}
