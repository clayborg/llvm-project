// The mock GPU plug-in connects its GPU target when this is called.
void gpu_initialize(void) {}

int main(void) {
  gpu_initialize();
  return 0; // break here
}
