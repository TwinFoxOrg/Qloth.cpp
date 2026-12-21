#!/usr/bin/env bash
# Runs the real kernels + reference kernels + graph runner + bench on the CPU: one std::thread per CUDA
# thread, std::barrier for __syncthreads / warp shuffles, kernel launches recorded and replayed for graph
# capture. Slow (minutes) but exercises index math, barriers and the whole parity suite, including the
# optimised-vs-reference (`*_ref`) device parity. Every translation unit is compiled with -Wall -Wextra
# -Werror (zero warnings required).
#   usage: bash tests/cuda_host_shim/emu/run_emulation.sh [bench args, default: --mode parity --quick]
# Numerics differ slightly from a GPU (libm tanh/exp, no fast-math); it validates logic, not timing.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
here="$root/tests/cuda_host_shim/emu"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
flags=(-std=c++20 -O1 -pthread -fno-strict-aliasing -Wall -Wextra -Werror -Wno-unknown-pragmas -I "$here" -I "$root/cuda" -I "$root/include")
objs=()
pids=()
for src in "$root"/cuda/qloth_kernels.cu "$root"/cuda/qloth_kernels_ref.cu "$root"/cuda/qloth_graph_runner.cu; do
  obj="$out/$(basename "$src" .cu).o"
  g++ "${flags[@]}" -x c++ -c "$src" -o "$obj" &
  pids+=($!)
  objs+=("$obj")
done
g++ "${flags[@]}" -c "$here/emu_main.cpp" -o "$out/emu_main.o" &
pids+=($!)
objs+=("$out/emu_main.o")
for pid in "${pids[@]}"; do wait "$pid"; done  # `wait` with no argument would hide a failed compile
g++ -pthread "${objs[@]}" -o "$out/emu_bench"
if [ "$#" -eq 0 ]; then set -- --mode parity --quick; fi
"$out/emu_bench" "$@"
