__attribute__((noinline)) int leaf(int v) { return v * 3; }

static inline __attribute__((always_inline)) int accum(int n) {
  int result = 0; // break here
  for (int i = 0; i < n; ++i) {
    int value = leaf(i);
    result += value;
  }
  return result;
}

int main(void) { return accum(4) == 18 ? 0 : 1; }
