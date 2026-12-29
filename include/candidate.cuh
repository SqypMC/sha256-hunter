// Candidate-string generation for the GPU search kernels.
//
// Each candidate is deterministically derived from a 64-bit index: the index
// is written out as a fixed-width, zero-left-padded string over the chosen
// charset. This lets the whole search space be partitioned across threads
// and batches purely by integer index, with no shared state and no need to
// materialize candidates on the host.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "constants.hpp"

namespace candidate {

// Hard cap on candidate length. This keeps per-thread local arrays small
// (register-resident) and stays comfortably under the 55-byte limit required
// for single-block SHA-256 (see sha256.cuh). 32 hex characters is already far
// beyond what a GPU brute-force search can exhaustively cover in practice.
// Kept in sync with limits::kMaxCandidateLength (constants.hpp), which is
// what host-only code validates --length against.
constexpr int kMaxCandidateLength = (int)limits::kMaxCandidateLength;

__device__ __constant__ static const char HEX_CHARSET[16] = {
    '0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'
};
constexpr uint32_t kHexCharsetSize = (uint32_t)limits::kHexCharsetSize;

// Encodes `index` as a base-16 string of exactly `length` characters
// (left-padded with '0'), written into out[0..length-1]. `length` must be
// <= kMaxCandidateLength.
__device__ __forceinline__ void generate_hex(uint64_t index, uint32_t length, uint8_t* out) {
    for (int i = (int)length - 1; i >= 0; --i) {
        uint32_t digit = (uint32_t)(index & 0xFULL);
        index >>= 4;
        out[i] = (uint8_t)HEX_CHARSET[digit];
    }
}

} // namespace candidate
