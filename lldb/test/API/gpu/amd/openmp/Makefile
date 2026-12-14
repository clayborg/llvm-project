C_SOURCES := omp.c

# Build the OpenMP offload program with the ROCm clang that ships with hipcc.
override CC := $(dir $(HIPCC))../llvm/bin/clang
CFLAGS_EXTRAS := -fopenmp --offload-arch=native
LD_EXTRAS := -fopenmp --offload-arch=native

include Makefile.rules
