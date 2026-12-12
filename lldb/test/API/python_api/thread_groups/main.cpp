#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

static std::atomic<int> g_started{0};
static std::atomic<bool> g_done{false};

static void worker() {
  ++g_started;
  while (!g_done)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

int main() {
  std::vector<std::thread> workers;
  for (int i = 0; i < 3; ++i)
    workers.emplace_back(worker);
  // Every worker is running before the main thread stops.
  while (g_started < 3)
    std::this_thread::yield();
  int stops = 1; // break here
  ++stops;       // break again
  // The test ends the process: it never leaves this loop.
  worker();
  return stops;
}
