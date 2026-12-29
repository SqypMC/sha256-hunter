cmake_minimum_required(VERSION 3.18)
project(sha256_hunter LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Tesla T4 = compute capability 7.5 (Turing). Override with
# -DCMAKE_CUDA_ARCHITECTURES=<other> to target different hardware.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3")
# --use_fast_math only affects floating-point transcendentals; SHA-256 here
# is pure 32-bit integer arithmetic, so this cannot change correctness.
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 --use_fast_math")

find_package(CUDAToolkit REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/include)

add_executable(sha256-hunter
    src/main.cpp
    src/cli.cpp
    src/sha256_cpu.cpp
    src/gpu_utils.cu
    src/gpu_search.cu
)

target_link_libraries(sha256-hunter PRIVATE CUDA::cudart)

# ---- CPU-only correctness tests (no GPU required; these run in CI) ----
enable_testing()
add_executable(test_vectors tests/test_vectors.cpp src/sha256_cpu.cpp)
target_include_directories(test_vectors PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME sha256_cpu_test_vectors COMMAND test_vectors)

message(STATUS "sha256-hunter: CMAKE_CUDA_ARCHITECTURES = ${CMAKE_CUDA_ARCHITECTURES}")
