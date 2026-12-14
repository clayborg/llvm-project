#include <stdio.h>

#define N 8

int main(void) {
  int in_arr[N], out_arr[N];
  for (int i = 0; i < N; i++) {
    in_arr[i] = 100 + i;
    out_arr[i] = 0;
  }
  int firstpriv_val = 42;
#pragma omp target map(to : in_arr[0 : N]) map(tofrom : out_arr[0 : N])        \
    firstprivate(firstpriv_val)
  {
    int priv_val = 7; // GPU BREAKPOINT
    out_arr[0] = in_arr[0] + priv_val + firstpriv_val;
  }
  printf("out[0]=%d\n", out_arr[0]);
  return 0;
}
