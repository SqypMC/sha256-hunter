#include "gpu_utils.hpp"

void print_device_info() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        std::printf("No CUDA-capable device detected (%s).\n",
                     err == cudaSuccess ? "device count is 0" : cudaGetErrorString(err));
        std::printf("In Google Colab: Runtime > Change runtime type > Hardware accelerator > GPU (T4).\n");
        return;
    }

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        std::printf("Device %d: %s\n", i, prop.name);
        std::printf("  Compute capability   : %d.%d\n", prop.major, prop.minor);
        std::printf("  SM count             : %d\n", prop.multiProcessorCount);
        std::printf("  Max threads / block  : %d\n", prop.maxThreadsPerBlock);
        std::printf("  Max threads / SM     : %d\n", prop.maxThreadsPerMultiProcessor);
        std::printf("  Warp size            : %d\n", prop.warpSize);
        std::printf("  Global memory        : %.2f GB\n", prop.totalGlobalMem / 1e9);
        std::printf("  L2 cache size        : %.2f MB\n", prop.l2CacheSize / 1e6);
        std::printf("  Core clock           : %.0f MHz\n", prop.clockRate / 1e3);
        std::printf("  Memory clock         : %.0f MHz\n", prop.memoryClockRate / 1e3);
        std::printf("  Memory bus width     : %d-bit\n", prop.memoryBusWidth);
        std::printf("  Unified addressing   : %s\n", prop.unifiedAddressing ? "yes" : "no");
    }
    std::printf(
        "\nNote: these are the specifications CUDA reports for the attached device.\n"
        "Actual achieved throughput depends on the kernel and must be measured with\n"
        "--benchmark; it is not predicted from these numbers.\n");
}

bool select_best_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return false;
    CUDA_CHECK(cudaSetDevice(0));
    return true;
}
