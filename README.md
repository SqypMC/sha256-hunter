# SHA-256 Hunter — CUDA Edition

A GPU-parallel SHA-256 brute-force search and throughput benchmark, built for
CUDA-enabled Google Colab with a Tesla T4.

**Scope, by design:** this tool only ever searches candidate strings that it
generates itself from a chosen charset and length (currently: lowercase hex,
`0-9a-f`). It does not accept wordlists, does not target third-party
credentials, and performs no dictionary or rule-based password attacks. It
exists for: learning CUDA kernel design, benchmarking GPU throughput, and
recovering digests of synthetic test data you generated yourself (e.g.
"what hex string did I just hash?" for a CTF-style puzzle or a correctness
test). Use it only against hashes you are authorized to search.

## Repository layout

```
sha256-hunter/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── sha256.cuh           # device-side single-block SHA-256
│   ├── candidate.cuh        # device-side candidate string generation
│   ├── constants.hpp        # CUDA-qualifier-free constants shared by host & device code
│   ├── search_space.hpp     # overflow-safe charset_size^length computation
│   ├── sha256_cpu.hpp       # host reference SHA-256 (independent implementation)
│   ├── gpu_search.hpp       # search/benchmark entry points
│   ├── gpu_utils.hpp        # CUDA error checking, device info
│   └── cli.hpp              # argument parsing
├── src/
│   ├── main.cpp             # CLI entry point, selftest, reporting
│   ├── cli.cpp
│   ├── sha256_cpu.cpp
│   ├── gpu_utils.cu
│   └── gpu_search.cu        # search_kernel, benchmark_kernel, host launch loop
├── tests/
│   └── test_vectors.cpp     # CPU-only correctness tests (run in CI, no GPU needed)
├── scripts/
│   ├── colab_setup.sh       # build on a Colab GPU runtime
│   └── run_benchmark.sh     # --info + --benchmark in one step
└── .github/workflows/build.yml
```

## Quick start on Google Colab

In a Colab notebook, with a GPU runtime selected (**Runtime → Change runtime
type → Hardware accelerator → GPU**, T4 is the default free-tier GPU):

```bash
!git clone <this-repo-url> sha256-hunter
%cd sha256-hunter
!bash scripts/colab_setup.sh
```

Or step by step:

```bash
!nvidia-smi                      # confirm a T4 is attached
!nvcc --version                  # Colab ships a CUDA toolkit already
!apt-get -qq install cmake
!mkdir -p build && cd build && cmake .. -DCMAKE_CUDA_ARCHITECTURES=75 && make -j$(nproc)
!./build/sha256-hunter --info
!./build/sha256-hunter --selftest
!./build/sha256-hunter --benchmark
```

## CLI usage

```
sha256-hunter --help
sha256-hunter --info
sha256-hunter --benchmark [--benchmark-length N] [--benchmark-batch N]
                          [--benchmark-iterations N] [--benchmark-warmup N]
sha256-hunter --selftest [--length N]
sha256-hunter --hash HASH --charset hex [--length N]
              [--batch-size N] [--max-candidates N] [--quiet]
```

- `--info` prints the CUDA device(s) detected (name, SM count, compute
  capability, memory, clocks). No search or benchmark runs.
- `--benchmark` measures real throughput on synthetic candidates that cannot
  match (see "No fabricated numbers" below). It does not search for any hash.
- `--selftest` generates a random hex string of `--length` characters
  (default 6), hashes it on the CPU, then runs the GPU search for that digest
  and confirms the exact candidate and index come back. Exits non-zero if
  anything disagrees.
- `--hash HASH --charset hex --length N` searches every `N`-character hex
  string, in index order, for one whose SHA-256 equals `HASH`.

Example:

```bash
./sha256-hunter --hash 2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824 \
                --charset hex --length 5
```

(`2cf24dba...` is the SHA-256 of the ASCII string `hello` — included here
as a worked example, not a secret. It is 64 hex characters, but you'll notice
it isn't a candidate this particular search can ever produce: `hello` isn't
a 5-character hex string. Use `--selftest` for a search guaranteed to
succeed, or hash your own 5-character hex string and search for that.)

### Search space limits

Candidates are enumerated as `charset_size^length` possibilities. For hex,
`16^15` (≈1.15 × 10¹⁸) is the largest length whose full space fits in a
64-bit counter; `16^16` is exactly 2⁶⁴ and overflows. For `--length` ≥ 16 you
must pass `--max-candidates` to bound how much of the space is actually
searched — the tool refuses to guess an unbounded run time for you.
`--length` is capped at 32 regardless (`candidate::kMaxCandidateLength`),
which keeps per-thread candidate buffers register-resident.

## CUDA architecture notes

**Target:** Tesla T4 (Turing, compute capability `sm_75`), 40 SMs. The build
targets `sm_75` by default (`CMAKE_CUDA_ARCHITECTURES=75`); override with
`-DCMAKE_CUDA_ARCHITECTURES=<arch>` for other GPUs.

**Single-block SHA-256.** Every candidate is ≤ 32 bytes, well under the
55-byte limit for a message (plus padding) to fit in one 64-byte SHA-256
block. This means each thread performs exactly one block transform — no
loops over multiple blocks, no branching on message length inside the hot
path — which keeps the whole computation in registers.

**Constant memory for round constants.** The 64 SHA-256 round constants
(`K[0..63]`) live in `__constant__` memory. Every thread in a warp reads the
same `K[i]` on the same round, so this broadcasts in a single transaction
instead of hitting the general memory hierarchy.

**One candidate, one thread, no shared memory.** Candidate generation and
hashing have no cross-thread data dependency, so the kernel uses plain
one-thread-per-candidate parallelism with grid-stride-free indexing
(`index = start_index + blockIdx.x * blockDim.x + threadIdx.x`). This keeps
occupancy simple to reason about and avoids shared-memory bank-conflict
concerns entirely.

**Minimal host-device synchronization.** The host launches one kernel per
batch (default ~16.8M candidates), synchronizes once, and checks a single
`int` found-flag — not one sync per candidate or per warp. Within a batch,
the found-flag is also checked at kernel entry so threads in later
still-launched work skip computation once a match is already recorded.

**Early, safe stop.** The matching thread claims the find with
`atomicCAS(found_flag, 0, 1)`, so exactly one write of the winning index
survives even if (pathologically) more than one thread matches in the same
batch. The host loop stops launching further batches as soon as it observes
the flag — no partial writes, no reading the index before it's valid.

**Launch configuration.** 256 threads per block (good default occupancy for
a simple integer-bound kernel on Turing), grid size computed from the batch
size. `--batch-size` lets you trade off progress-reporting granularity
against per-launch overhead.

**No shortcuts that change correctness.** `--use_fast_math` is enabled in
the CUDA release flags, but it only affects floating-point transcendental
approximations; this kernel is pure 32-bit integer arithmetic (rotations,
XOR, modular addition), so it cannot alter the computed digest.

## Correctness

Two independent SHA-256 implementations exist in this repo on purpose:

1. `src/sha256_cpu.cpp` — a plain, arbitrary-length host implementation.
2. `include/sha256.cuh` — the single-block device implementation used by the
   search/benchmark kernels.

`tests/test_vectors.cpp` checks the CPU implementation against FIPS 180-4 /
widely-cited vectors, including the empty string, `"abc"`, and the
standard 448-bit two-block vector (so the multi-block padding path is
exercised, not just the common single-block case):

```bash
cd build && ctest --output-on-failure
```

This is what runs in CI (`.github/workflows/build.yml`), since GitHub-hosted
runners have no GPU to exercise the device code on.

The device implementation is checked at runtime, on real hardware, via
`--selftest`: a candidate is chosen uniformly at random, hashed with the CPU
reference implementation, and the GPU search is then run for that digest.
Passing confirms end-to-end agreement between candidate generation, the
device SHA-256 implementation, the comparison logic, and the atomic
found-flag handling — all in one run, on the actual GPU.

## Benchmarking — no fabricated numbers

`--benchmark` runs a kernel with the identical cost profile as the real
search kernel (candidate generation + one single-block SHA-256 per thread),
but compared against a sentinel digest value that no generated candidate can
ever produce. This means:

- every thread always does the full, real computation (no early exit skews
  the measurement one way or the other), and
- the result is folded into an atomic counter the compiler cannot prove is
  dead code, so the computation cannot be optimized away.

It performs, in order:
1. `--benchmark-warmup` (default 3) untimed launches, to absorb context
   creation, JIT/caching, and clock-ramp effects.
2. `--benchmark-iterations` (default 10) timed launches, each measured with
   `cudaEvent` start/stop (device-side timing, not wall-clock host timing).
3. Reports best and mean throughput across those iterations, in H/s, MH/s,
   and GH/s.

No throughput number is hardcoded anywhere in this project. Every number
`--benchmark` or `--hash` prints is measured on whatever GPU is actually
attached, at the time it runs; it will differ by batch size, GPU model, and
driver/toolkit version, and this README does not claim a specific figure for
the T4. If you want a number, run `--benchmark` yourself.

## Build requirements

- CUDA Toolkit (nvcc) matching your driver — Colab provides one by default.
- CMake ≥ 3.18.
- A C++17 host compiler (g++ on Colab's Ubuntu image works out of the box).
- `CMAKE_CUDA_ARCHITECTURES` defaults to `75` (Tesla T4); pass a different
  value for other GPUs (e.g. `86` for Ampere, `90` for Hopper).

## Manual build (any Linux x86-64 host with CUDA installed)

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
make -j$(nproc)
./sha256-hunter --info
```

## Continuous integration

`.github/workflows/build.yml` installs the CUDA toolkit on a standard
GitHub-hosted (GPU-less) runner, configures and builds the full project with
CMake, and runs the CPU-only `ctest` suite. This verifies the project
compiles cleanly against the CUDA toolchain on every push, and that the CPU
reference SHA-256 is correct — but it cannot execute the GPU kernels, since
hosted runners have no NVIDIA GPU. Run `--selftest` on real hardware (e.g.
Colab) for an end-to-end GPU correctness check.

## Limitations

- Only the `hex` charset is implemented (`--charset hex`); the CLI validates
  this explicitly and rejects anything else.
- Candidates longer than 32 characters are rejected; this is a deliberate
  cap on `candidate::kMaxCandidateLength`, not a sign the rest of the
  algorithm would be unsafe past it — it exists to keep per-thread local
  arrays small and register-resident.
- This tool brute-forces a space it enumerates itself. It has no notion of
  dictionaries, rules, masks-from-wordlists, or credential lists, and is not
  intended to be extended into one for use against data you don't control.
