#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <thread>

// Memory with known contents and different permissions, so the test can check
// what ends up in the core file.
const size_t g_region_size = 0x4000;
const char g_pattern[] = "ELF core file test pattern";
char g_data[] = "ELF core file test data";
char *g_heap = nullptr;
char *g_readwrite_region = nullptr;
char *g_readonly_region = nullptr;
char *g_no_access_region = nullptr;
int *volatile g_null = nullptr;

std::atomic<int> g_num_threads_ready(0);
std::atomic<bool> g_crash(false);

static char *map_region(int protection) {
  void *region = mmap(nullptr, g_region_size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (region == MAP_FAILED)
    abort();
  for (size_t offset = 0; offset < g_region_size; offset += 0x1000)
    memcpy((char *)region + offset, g_pattern, sizeof(g_pattern));
  if (mprotect(region, g_region_size, protection) != 0)
    abort();
  return (char *)region;
}

static void worker(int index) {
  // Give the floating point registers of each thread a different value.
  volatile double value = index + 0.5;
  value = value * 3.0;
  ++g_num_threads_ready;
  while (true) {
    if (index == 1 && g_crash)
      *g_null = index; // crash here
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

int main(int argc, char **argv) {
  g_heap = (char *)malloc(sizeof(g_pattern));
  memcpy(g_heap, g_pattern, sizeof(g_pattern));
  g_readwrite_region = map_region(PROT_READ | PROT_WRITE);
  g_readonly_region = map_region(PROT_READ);
  g_no_access_region = map_region(PROT_NONE);

  std::thread thread1(worker, 1);
  std::thread thread2(worker, 2);
  while (g_num_threads_ready != 2)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

  if (argc > 1 && strcmp(argv[1], "crash") == 0)
    g_crash = true;
  else
    g_data[0] = 'e'; // break here

  thread1.join();
  thread2.join();
  return 0;
}
