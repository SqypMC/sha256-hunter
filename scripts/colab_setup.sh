#!/bin/bash
# Build sha256-hunter on a Google Colab GPU runtime.
#
# Before running this: in Colab, go to Runtime > Change runtime type >
# Hardware accelerator > GPU (T4 is the default free-tier GPU).
set -euo pipefail

echo "== sha256-hunter: Google Colab setup =="

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
    echo "No GPU detected. In Colab: Runtime > Change runtime type > GPU (T4)." >&2
    exit 1
fi
nvidia-smi

if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc not found. Colab GPU runtimes ship a CUDA toolkit by default;" >&2
    echo "if this is missing, install one matching your driver before continuing." >&2
    exit 1
fi
nvcc --version

apt-get update -qq
apt-get install -y -qq cmake >/dev/null

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
make -j"$(nproc)"

echo
echo "Build complete: $PROJECT_DIR/build/sha256-hunter"
echo
echo "Try:"
echo "  ./build/sha256-hunter --info"
echo "  ./build/sha256-hunter --selftest"
echo "  ./build/sha256-hunter --benchmark"
