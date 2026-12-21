#!/usr/bin/env bash
# Build Qloth-Engine v1 (llama.cpp b12845 + qloth surgical patches) with CUDA.
# Needs no system CUDA: creates a temporary conda-forge env (nvcc 12.8 + gcc 13) and cleans it up afterwards.
# Usage: CUDA_ARCH=86 DEST=./bin/qloth-engine-b12845 bash scripts/build.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$(mktemp -d)}"
TC="${TC:-$WORK/cuda-build}"
DEST="${DEST:-$ROOT/bin/qloth-engine-b12845}"
ARCH="${CUDA_ARCH:-86}"
LLAMA_TAG="${LLAMA_TAG:-b12845}"

cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

mkdir -p "$TC"
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$TC" bin/micromamba
MAMBA_ROOT_PREFIX="$TC/root" "$TC/bin/micromamba" create -y -p "$TC/env" -c conda-forge \
  cuda-version=12.8 cuda-nvcc cuda-cudart-dev libcublas-dev cuda-nvml-dev gcc=13 gxx=13 cmake ninja git patch patchelf

E="$TC/env"
export PATH="$E/bin:$PATH" CUDA_PATH="$E" CUDAToolkit_ROOT="$E"

git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$WORK/src"
cd "$WORK/src"
for p in qloth_drafter_vocab_prune qloth_spec_trace qloth_keqv_kv_compress qloth_adaptive_nmax qloth_openai_harness qloth_longctx_vram qloth_speed_opt qloth_parallel_opt qloth_vram_breakthrough; do
  patch -p1 --forward -i "$ROOT/patches/$p.patch"
done

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$E/bin/gcc" -DCMAKE_CXX_COMPILER="$E/bin/g++" -DCMAKE_CUDA_HOST_COMPILER="$E/bin/g++" \
  -DCMAKE_CUDA_COMPILER="$E/bin/nvcc" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DGGML_NATIVE=ON \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=ON

cmake --build build -j "$(nproc)" --target llama-server llama-completion llama-bench llama-quantize \
  llama-speculative-simple llama-cli llama-perplexity llama-batched-bench test-backend-ops

mkdir -p "$DEST"
cp -a build/bin/* "$DEST/"
for l in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
  cp -L "$E/targets/x86_64-linux/lib/$l" "$DEST/"
done
for f in "$DEST"/*; do
  [[ -L "$f" ]] || ! file -b "$f" | grep -q ELF || "$E/bin/patchelf" --set-rpath '$ORIGIN' "$f"
done

"$DEST/test-backend-ops" -o FLASH_ATTN_EXT -b CUDA0 -p "hsk=640" | tail -2
echo "Qloth-Engine v1 installed to $DEST (sm_${ARCH})"
