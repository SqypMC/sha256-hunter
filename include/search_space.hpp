#pragma once
#include <cstdint>
#include <optional>

// Computes charset_size^length as a uint64_t, returning std::nullopt if the
// result would overflow 64 bits. Used to decide whether a search can be
// bounded automatically (small length) or whether the caller must supply an
// explicit --max-candidates limit (large length).
inline std::optional<uint64_t> compute_total_space(uint64_t charset_size, uint32_t length) {
    unsigned __int128 total = 1;
    const unsigned __int128 max64 = (unsigned __int128)UINT64_MAX;
    for (uint32_t i = 0; i < length; ++i) {
        total *= charset_size;
        if (total > max64) return std::nullopt;
    }
    return (uint64_t)total;
}
