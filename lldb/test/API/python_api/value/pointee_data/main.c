#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

int main(void) {
  long page = sysconf(_SC_PAGESIZE);
  char *mem = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  // Unmap the second page; a debugger can still read a mapped page that the
  // program can't.
  munmap(mem + page, page);
  // The last 3 readable bytes before the unmapped page.
  char *tail = mem + page - 3;
  memcpy(tail, "abc", 3);
  return 0; // break here
}
