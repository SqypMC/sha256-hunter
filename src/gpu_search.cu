#include "gpu_search.hpp"
#include "sha256.cuh"
#include "candidate.cuh"
#include "gpu_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace {

// Default candidates-per-launch when the caller doesn't specify one. Chosen
// to keep each kernel launch in the tens-of-milliseconds range on a T4 (so
// the found-flag is checked often enough for a responsive stop) while still
// amortizing launch overhead well.
constexpr uint64_t kDefaultBatchSize = 1ull << 24; // ~16.8M candidates/launch

// Brute-force search kernel. Each thread derives exactly one candidate from
// its global index, hashes it, and compares against the fixed target. On a
// match it sets `found_flag` via atomicCAS (so exactly one thread records the
// winning index even if, pathologically, more than one candidate collided)
// and the host stops launching further batches once it observes the flag.
//
// `found_flag` is also checked at kernel entry so that once a match has been
// found in an earlier batch within the same "wave" of launches, later threads
// skip computation (this only matters if the caller pipelines launches;
// the host loop here synchronizes each batch, so it is primarily a cheap
// safety guard against doing unnecessary work after a match).
__global__ void search_kernel(uint64_t start_index, uint64_t batch_size, uint32_t length,
                               uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                               uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
                               int* found_flag, uint64_t* found_index) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;
    if (*found_flag) return;

    uint64_t index = start_index + tid;
    uint8_t cand[candidate::kMaxCandidateLength];
    candidate::generate_hex(index, length, cand);

    uint32_t digest[8];
    sha256_device::sha256_single_block(cand, length, digest);

    if (digest[0] == t0 && digest[1] == t1 && digest[2] == t2 && digest[3] == t3 &&
        digest[4] == t4 && digest[5] == t5 && digest[6] == t6 && digest[7] == t7) {
        if (atomicCAS(found_flag, 0, 1) == 0) {
            *found_index = index;
        }
    }
}

// Benchmark kernel: identical cost profile to search_kernel (candidate
// generation + one single-block SHA-256), but compared against a sentinel
// value no generated candidate can ever produce, so it always does the full
// computation with no early-exit skew. The result is folded into `sink` via
// an atomic that in practice never fires, which prevents the compiler from
// proving the hash is dead code and eliding it.
__global__ void benchmark_kernel(uint64_t start_index, uint64_t batch_size, uint32_t length,
                                  uint32_t* sink) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    uint64_t index = start_index + tid;
    uint8_t cand[candidate::kMaxCandidateLength];
    candidate::generate_hex(index, length, cand);

    uint32_t digest[8];
    sha256_device::sha256_single_block(cand, length, digest);

    if (digest[0] == 0xFFFFFFFFu && digest[1] == 0xFFFFFFFFu) {
        atomicAdd(sink, 1u);
    }
}

void launch_config(uint64_t batch_size, int& grid, int& block) {
    block = 256; // good default occupancy for simple integer kernels on sm_75
    uint64_t needed_blocks = (batch_size + block - 1) / block;
    if (needed_blocks < 1) needed_blocks = 1;
    if (needed_blocks > (uint64_t)INT32_MAX) needed_blocks = INT32_MAX;
    grid = (int)needed_blocks;
}

} // namespace

SearchResult run_search(const SearchParams& p) {
    SearchResult result;

    uint64_t batch_size = p.batch_size != 0 ? p.batch_size : kDefaultBatchSize;

    int* d_found = nullptr;
    uint64_t* d_found_index = nullptr;
    CUDA_CHECK(cudaMalloc(&d_found, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_found_index, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_found, 0, sizeof(int)));

    auto t_start = std::chrono::steady_clock::now();
    uint64_t processed = 0;
    int h_found = 0;
    uint64_t h_found_index = 0;

    for (uint64_t start = 0; start < p.max_candidates && !h_found; start += batch_size) {
        uint64_t this_batch = std::min(batch_size, p.max_candidates - start);
        int grid, block;
        launch_config(this_batch, grid, block);

        search_kernel<<<grid, block>>>(
            start, this_batch, p.length,
            p.target_hash[0], p.target_hash[1], p.target_hash[2], p.target_hash[3],
            p.target_hash[4], p.target_hash[5], p.target_hash[6], p.target_hash[7],
            d_found, d_found_index);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        processed += this_batch;
        CUDA_CHECK(cudaMemcpy(&h_found, d_found, sizeof(int), cudaMemcpyDeviceToHost));

        if (p.verbose) {
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - t_start).count();
            double rate = elapsed > 0 ? (double)processed / elapsed : 0.0;
            std::fprintf(stderr, "\r[search] tested=%llu  elapsed=%.2fs  rate=%.2f MH/s   ",
                         (unsigned long long)processed, elapsed, rate / 1e6);
            std::fflush(stderr);
        }
    }
    if (p.verbose) std::fprintf(stderr, "\n");

    if (h_found) {
        CUDA_CHECK(cudaMemcpy(&h_found_index, d_found_index, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        result.found = true;
        result.candidate_index = h_found_index;
        result.candidate_string.resize(p.length);
        uint64_t n = h_found_index;
        static const char hexd[] = "0123456789abcdef";
        for (int i = (int)p.length - 1; i >= 0; --i) {
            result.candidate_string[i] = hexd[n & 0xF];
            n >>= 4;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    result.candidates_tested = processed;
    result.elapsed_seconds = std::chrono::duration<double>(t_end - t_start).count();

    cudaFree(d_found);
    cudaFree(d_found_index);
    return result;
}

BenchmarkResult run_benchmark(uint64_t batch_size, int warmup_iterations, int iterations, uint32_t length) {
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_sink, 0, sizeof(uint32_t)));

    int grid, block;
    launch_config(batch_size, grid, block);

    // Warm-up: pays for context/JIT/clock-ramp effects before any timed run.
    for (int i = 0; i < warmup_iterations; ++i) {
        benchmark_kernel<<<grid, block>>>((uint64_t)i * batch_size, batch_size, length, d_sink);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    double best_rate = 0.0;
    double rate_sum = 0.0;
    double total_elapsed = 0.0;
    uint64_t total_processed = 0;

    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaEventRecord(ev_start));
        benchmark_kernel<<<grid, block>>>((uint64_t)(warmup_iterations + i) * batch_size, batch_size, length, d_sink);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        double seconds = ms / 1000.0;
        double rate = seconds > 0 ? (double)batch_size / seconds : 0.0;

        best_rate = std::max(best_rate, rate);
        rate_sum += rate;
        total_elapsed += seconds;
        total_processed += batch_size;

        std::fprintf(stderr, "[benchmark] iteration %d/%d: %.3f ms, %.2f MH/s\n",
                     i + 1, iterations, ms, rate / 1e6);
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_sink);

    BenchmarkResult r;
    r.best_hashes_per_second = best_rate;
    r.mean_hashes_per_second = iterations > 0 ? rate_sum / iterations : 0.0;
    r.candidates_processed = total_processed;
    r.elapsed_seconds = total_elapsed;
    return r;
}
