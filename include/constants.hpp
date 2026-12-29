// Plain, CUDA-qualifier-free constants shared between host-only translation
// units (compiled by the regular C++ compiler) and device translation units
// (compiled by nvcc). Keeping this header free of __device__/__constant__/
// __forceinline__ means it is always safe to include from main.cpp / cli.cpp,
// independent of how those macros are defined for the host compiler.
#pragma once
#include <cstdint>

namespace limits {

// Must match candidate::kMaxCandidateLength in candidate.cuh.
constexpr uint32_t kMaxCandidateLength = 32;

// Must match candidate::kHexCharsetSize in candidate.cuh.
constexpr uint64_t kHexCharsetSize = 16;

} // namespace limits
