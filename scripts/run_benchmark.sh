#!/bin/bash
# Runs --info followed by a standard --benchmark pass. Pass a path to the
# binary as the first argument if it isn't at the default build location.
set -euo pipefail

BIN="${1:-./build/sha256-hunter}"

if [ ! -x "$BIN" ]; then
    echo "Binary not found or not executable: $BIN" >&2
    echo "Build it first, e.g.: bash scripts/colab_setup.sh" >&2
    exit 1
fi

"$BIN" --info
echo
"$BIN" --benchmark \
    --benchmark-length 8 \
    --benchmark-batch 16777216 \
    --benchmark-iterations 10 \
    --benchmark-warmup 3
