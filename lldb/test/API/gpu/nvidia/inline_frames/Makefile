NVCC_SOURCES := inline_frames.cu
# Line tables (-lineinfo) instead of device debug information (-G): the inlined
# functions are described only by NVIDIA's line-table inline information.
# `override` keeps a NVCC_DEBUGFLAGS on make's command line from changing that.
override NVCC_DEBUGFLAGS := -lineinfo

include Makefile.rules
