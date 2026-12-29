#pragma once
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

enum class Mode { Help, Info, Benchmark, SelfTest, Search };

struct CliError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Options {
    Mode mode = Mode::Help;

    // --hash / search mode
    std::string hash_hex;
    std::string charset = "hex";
    uint32_t length = 8;
    std::optional<uint64_t> batch_size;
    std::optional<uint64_t> max_candidates;
    bool quiet = false;

    // --benchmark mode
    uint32_t benchmark_length = 8;
    uint64_t benchmark_batch = 1ull << 24;
    int benchmark_iterations = 10;
    int benchmark_warmup = 3;

    // --selftest mode
    uint32_t selftest_length = 6;
};

// Parses argv. Throws CliError with a human-readable message on any invalid
// or unrecognized argument.
Options parse_args(int argc, char** argv);
