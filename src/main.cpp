// sha256-hunter: GPU-accelerated SHA-256 candidate search for CUDA (Tesla T4 target).
//
// Scope and intent: this tool brute-forces over candidate strings that it
// itself generates from a chosen charset and length (currently: hexadecimal).
// It is meant for CUDA learning, GPU throughput benchmarking, and verifying
// digests of your own synthetic test data. It does not accept wordlists,
// does not target third-party credentials, and performs no dictionary or
// rule-based password attacks. See README.md for the full usage policy.
#include "cli.hpp"
#include "constants.hpp"
#include "gpu_utils.hpp"
#include "gpu_search.hpp"
#include "sha256_cpu.hpp"
#include "search_space.hpp"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <random>

namespace {

void print_usage() {
    std::cout <<
R"(sha256-hunter - GPU-accelerated SHA-256 candidate search (CUDA, Tesla T4)

USAGE:
  sha256-hunter --help
  sha256-hunter --info
  sha256-hunter --benchmark [--benchmark-length N] [--benchmark-batch N]
                            [--benchmark-iterations N] [--benchmark-warmup N]
  sha256-hunter --selftest [--length N]
  sha256-hunter --hash HASH --charset hex [--length N]
                [--batch-size N] [--max-candidates N] [--quiet]

OPTIONS:
  --help                   Show this help text and exit.
  --info                   Print detected CUDA device information and exit.
  --benchmark              Measure raw single-block SHA-256 throughput on
                            synthetic candidates. No hash search is performed,
                            and no number here is a claim about search time
                            for any specific target -- it is only ever the
                            value actually measured on the attached GPU.
  --selftest               Generate a random candidate, hash it on the CPU,
                            then confirm the GPU search recovers it. Exits
                            non-zero on failure.
  --hash HASH              Target SHA-256 digest: exactly 64 hex characters.
  --charset hex            Candidate alphabet. Only "hex" (0-9a-f) is
                            currently implemented.
  --length N               Candidate length in characters (default: 8).
                            Must be between 1 and 32.
  --batch-size N           Candidates per kernel launch (default: ~16.8M).
  --max-candidates N       Upper bound on candidates to try. Required when
                            charset_size^length does not fit in 64 bits.
  --quiet                  Suppress progress output.

BENCHMARK OPTIONS:
  --benchmark-length N     Candidate length used for the benchmark kernel
                            (default: 8). Affects register use only slightly;
                            provided for completeness.
  --benchmark-batch N      Candidates per benchmark launch (default: ~16.8M).
  --benchmark-iterations N Timed iterations (default: 10).
  --benchmark-warmup N     Untimed warm-up launches before timing (default: 3).

EXAMPLES:
  ./sha256-hunter --info
  ./sha256-hunter --benchmark
  ./sha256-hunter --selftest
  ./sha256-hunter --hash 2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824 \
                   --charset hex --length 5
)";
}

std::string format_rate(double hps) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%.2f H/s  (%.4f MH/s, %.6f GH/s)", hps, hps / 1e6, hps / 1e9);
    return std::string(buf);
}

int cmd_info() {
    print_device_info();
    return 0;
}

int cmd_benchmark(const Options& opt) {
    if (!select_best_device()) {
        std::cerr << "No CUDA-capable device detected.\n";
        return 1;
    }
    if (opt.benchmark_length < 1 || opt.benchmark_length > limits::kMaxCandidateLength) {
        std::cerr << "--benchmark-length must be between 1 and " << limits::kMaxCandidateLength << "\n";
        return 1;
    }
    std::cout << "Running benchmark: batch=" << opt.benchmark_batch
              << " warmup=" << opt.benchmark_warmup
              << " iterations=" << opt.benchmark_iterations
              << " length=" << opt.benchmark_length << "\n";

    BenchmarkResult r = run_benchmark(opt.benchmark_batch, opt.benchmark_warmup,
                                       opt.benchmark_iterations, opt.benchmark_length);

    std::cout << "\nCandidates processed (timed): " << r.candidates_processed << "\n";
    std::cout << "Total timed elapsed          : " << r.elapsed_seconds << " s\n";
    std::cout << "Best iteration throughput     : " << format_rate(r.best_hashes_per_second) << "\n";
    std::cout << "Mean iteration throughput     : " << format_rate(r.mean_hashes_per_second) << "\n";
    std::cout << "\nThese figures are measured live on the detected GPU; they are not\n"
                 "fixed or assumed values and will vary by hardware and batch size.\n";
    return 0;
}

int cmd_selftest(const Options& opt) {
    if (!select_best_device()) {
        std::cerr << "No CUDA-capable device detected.\n";
        return 1;
    }
    uint32_t length = opt.selftest_length != 0 ? opt.selftest_length : opt.length;
    if (length < 1 || length > limits::kMaxCandidateLength) {
        std::cerr << "--length must be between 1 and " << limits::kMaxCandidateLength << "\n";
        return 1;
    }

    auto total_space_opt = compute_total_space(limits::kHexCharsetSize, length);
    if (!total_space_opt) {
        std::cerr << "Self-test length " << length << " is too large to search exhaustively.\n";
        return 1;
    }
    uint64_t total_space = *total_space_opt;

    std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<uint64_t> dist(0, total_space - 1);
    uint64_t chosen_index = dist(rng);

    std::string candidate_str(length, '0');
    {
        uint64_t n = chosen_index;
        static const char hexd[] = "0123456789abcdef";
        for (int i = (int)length - 1; i >= 0; --i) {
            candidate_str[i] = hexd[n & 0xF];
            n >>= 4;
        }
    }

    auto digest = sha256_cpu::hash(candidate_str);
    std::string digest_hex = sha256_cpu::to_hex(digest);

    std::cout << "Self-test: length=" << length << " candidates=" << total_space << "\n";
    std::cout << "Chosen candidate (hidden from search): " << candidate_str << "\n";
    std::cout << "Target digest: " << digest_hex << "\n";

    SearchParams params;
    params.target_hash = sha256_cpu::hex_to_words(digest_hex);
    params.length = length;
    params.max_candidates = total_space;
    params.batch_size = opt.batch_size.value_or(0);
    params.verbose = !opt.quiet;

    SearchResult result = run_search(params);

    if (result.found && result.candidate_string == candidate_str && result.candidate_index == chosen_index) {
        std::cout << "PASS: GPU search recovered the candidate correctly.\n";
        std::cout << "  candidates tested : " << result.candidates_tested << "\n";
        std::cout << "  elapsed           : " << result.elapsed_seconds << " s\n";
        return 0;
    }

    std::cout << "FAIL: ";
    if (!result.found) {
        std::cout << "search exhausted the space without finding the known candidate.\n";
    } else {
        std::cout << "search found \"" << result.candidate_string
                  << "\" (index " << result.candidate_index
                  << "), expected \"" << candidate_str << "\" (index " << chosen_index << ").\n";
    }
    return 1;
}

int cmd_search(const Options& opt) {
    if (!sha256_cpu::is_valid_hex_digest(opt.hash_hex)) {
        std::cerr << "Invalid --hash: expected exactly 64 hexadecimal characters, got "
                  << opt.hash_hex.size() << " characters.\n";
        return 1;
    }
    if (opt.length < 1 || opt.length > limits::kMaxCandidateLength) {
        std::cerr << "--length must be between 1 and " << limits::kMaxCandidateLength << "\n";
        return 1;
    }

    auto total_space_opt = compute_total_space(limits::kHexCharsetSize, opt.length);
    uint64_t max_candidates;
    if (total_space_opt) {
        max_candidates = opt.max_candidates ? std::min(*opt.max_candidates, *total_space_opt)
                                             : *total_space_opt;
    } else if (opt.max_candidates) {
        max_candidates = *opt.max_candidates;
    } else {
        std::cerr << "Search space for charset=hex length=" << opt.length
                  << " does not fit in 64 bits; pass --max-candidates to bound the search.\n";
        return 1;
    }
    if (max_candidates == 0) {
        std::cerr << "--max-candidates must be greater than 0\n";
        return 1;
    }

    if (!select_best_device()) {
        std::cerr << "No CUDA-capable device detected.\n";
        return 1;
    }

    SearchParams params;
    params.target_hash = sha256_cpu::hex_to_words(opt.hash_hex);
    params.length = opt.length;
    params.max_candidates = max_candidates;
    params.batch_size = opt.batch_size.value_or(0);
    params.verbose = !opt.quiet;

    std::cout << "Searching charset=hex length=" << opt.length
              << " space=" << max_candidates << " candidates\n";

    SearchResult result = run_search(params);

    if (result.found) {
        std::cout << "FOUND: " << result.candidate_string
                  << " (index " << result.candidate_index << ")\n";
    } else {
        std::cout << "NOT FOUND within " << result.candidates_tested << " candidates.\n";
    }
    std::cout << "candidates tested : " << result.candidates_tested << "\n";
    std::cout << "elapsed           : " << result.elapsed_seconds << " s\n";
    if (result.elapsed_seconds > 0) {
        std::cout << "average throughput: "
                  << format_rate((double)result.candidates_tested / result.elapsed_seconds) << "\n";
    }

    return result.found ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    try {
        opt = parse_args(argc, argv);
    } catch (const CliError& e) {
        std::cerr << "Error: " << e.what() << "\n\n";
        print_usage();
        return 1;
    }

    switch (opt.mode) {
        case Mode::Help:      print_usage(); return 0;
        case Mode::Info:      return cmd_info();
        case Mode::Benchmark: return cmd_benchmark(opt);
        case Mode::SelfTest:  return cmd_selftest(opt);
        case Mode::Search:    return cmd_search(opt);
    }
    return 1;
}
