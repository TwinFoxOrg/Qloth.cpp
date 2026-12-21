#!/usr/bin/env bash
# Type-checks every cuda/*.cu with the host shim in tests/cuda_host_shim (no CUDA toolkit needed).
# Zero errors AND zero warnings are required. This does not replace compiling with nvcc.
set -euo pipefail
cd "$(dirname "$0")/.."
status=0
for source in cuda/*.cu; do
  echo "Checking $source"
  output="$(g++ -std=c++20 -fsyntax-only -Wall -Wextra -Wpedantic -Wno-unknown-pragmas -I tests/cuda_host_shim -I cuda -I include -x c++ "$source" 2>&1)" || status=1
  if [ -n "$output" ]; then
    echo "$output"
    status=1
  fi
done
if [ "$status" -ne 0 ]; then
  echo "CUDA host-shim syntax check FAILED" >&2
  exit 1
fi
echo "CUDA host-shim syntax check passed"
