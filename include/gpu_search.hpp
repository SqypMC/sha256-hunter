#pragma once
#include <array>
#include <cstdint>
#include <string>

// Parameters for a bounded brute-force search over self-generated candidates.
// The search only ever evaluates candidates this process itself generates
// from the index range [0, max_candidates); it never consumes external
// wordlists or credential data.
struct SearchParams {
    std::array<uint32_t, 8> target_hash{}; // big-endian words, as from sha256_cpu::hex_to_words
    uint32_t length = 8;
    uint64_t max_candidates = 0;           // exclusive upper bound on candidate index
    uint64_t batch_size = 0;               // candidates per kernel launch (0 = auto)
    bool verbose = true;
};

struct SearchResult {
    bool found = false;
    uint64_t candidate_index = 0;
    std::string candidate_string;
    uint64_t candidates_tested = 0;
    double elapsed_seconds = 0.0;
};

SearchResult run_search(const SearchParams& params);

struct BenchmarkResult {
    double best_hashes_per_second = 0.0;
    double mean_hashes_per_second = 0.0;
    uint64_t candidates_processed = 0;
    double elapsed_seconds = 0.0;
};

// Runs `iterations` timed launches of `batch_size` synthetic SHA-256
// computations (candidates that provably cannot match, so no early exit
// occurs and every thread does full real work), after `warmup_iterations`
// untimed warm-up launches. This measures only raw single-block SHA-256
// throughput, independent of any particular target hash.
BenchmarkResult run_benchmark(uint64_t batch_size, int warmup_iterations, int iterations, uint32_t length);
