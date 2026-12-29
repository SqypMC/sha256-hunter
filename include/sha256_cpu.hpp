// Host-side SHA-256 reference implementation. Used for:
//   - validating the GPU implementation against known test vectors
//   - the synthetic self-test (hash a random candidate on the CPU, then
//     confirm the GPU search recovers it)
//   - parsing/validating the --hash CLI argument
//
// This is a plain, portable, arbitrary-length implementation (not restricted
// to one block), independent of the GPU single-block code path, so it acts
// as an honest cross-check rather than sharing a bug with the device code.
#pragma once
#include <array>
#include <cstdint>
#include <string>

namespace sha256_cpu {

std::array<uint8_t, 32> hash(const uint8_t* data, size_t len);
std::array<uint8_t, 32> hash(const std::string& s);
std::string to_hex(const std::array<uint8_t, 32>& digest);

// Returns true iff `s` is exactly 64 hexadecimal characters (upper or lower case).
bool is_valid_hex_digest(const std::string& s);

// Converts a validated 64-character hex digest into 8 big-endian 32-bit
// words, matching the internal SHA-256 state representation used by both
// the CPU and GPU implementations here. Caller must ensure is_valid_hex_digest(s).
std::array<uint32_t, 8> hex_to_words(const std::string& s);

} // namespace sha256_cpu
