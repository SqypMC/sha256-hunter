#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Aborts with a clear message on any CUDA runtime error. Used around every
// CUDA call on the host side so failures (bad device, OOM, driver mismatch)
// are reported precisely instead of silently corrupting results.
#define CUDA_CHECK(expr) do { \
    cudaError_t _cuda_check_err = (expr); \
    if (_cuda_check_err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error: %s\n  at %s:%d: %s\n", \
                     cudaGetErrorString(_cuda_check_err), __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

// Prints name, compute capability, SM count, memory and clock info for every
// visible CUDA device. Used by `--info`.
void print_device_info();

// Selects device 0. Returns false if no CUDA-capable device is visible.
bool select_best_device();
