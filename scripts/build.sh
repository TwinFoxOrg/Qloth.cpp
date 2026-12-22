#!/usr/bin/env bash
# Build Qloth.cpp (llama.cpp b12845 + qloth patches) for one backend.
#
# Usage: [BACKEND=cuda|metal|rocm|vulkan|sycl|cpu|mlx] [DEST=dir] bash scripts/build.sh
#   (BACKEND defaults to metal on macOS and to cuda everywhere else)
#
#   cuda    Linux x86_64. Needs no system CUDA: creates a temporary conda-forge env (nvcc 12.8 + gcc 13).
#           CUDA_ARCH=86 (RTX 30xx, default), 89 (RTX 40xx), ...
#   metal   macOS on Apple Silicon. Needs the Xcode command line tools and cmake.
#   rocm    AMD. Needs ROCm. HIP_ARCH=gfx1030,gfx1100,... (default: the GPUs in this machine)
#   vulkan  Any GPU. Needs the Vulkan + SPIRV headers and glslc.
#   sycl    Intel. Needs oneAPI (source setvars.sh first).
#   mlx     macOS on Apple Silicon. Installs the MLX runtime in mlx/ into a venv.
# Extra cmake flags: QLOTH_CMAKE_ARGS="..."
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_TAG="${LLAMA_TAG:-b12845}"
JOBS="${JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)}"

if [[ -z "${BACKEND:-}" ]]; then
  if [[ "$(uname -s)" == Darwin ]]; then BACKEND=metal; else BACKEND=cuda; fi
fi
echo "backend: $BACKEND"

if [[ "$BACKEND" == cuda ]]; then
  DEST="${DEST:-$ROOT/bin/qloth-engine-b12845}"
else
  DEST="${DEST:-$ROOT/bin/qloth-engine-b12845-$BACKEND}"
fi

if [[ "$BACKEND" == mlx ]]; then
  python3 -m venv "$DEST"
  "$DEST/bin/pip" install -q "$ROOT/mlx[test]"
  "$DEST/bin/python" -c 'import mlx.core as mx; d = mx.default_device(); print("device:", d, mx.device_info(d)["device_name"])'
  "$DEST/bin/python" -m pytest -q -rP "$ROOT/mlx/tests"
  echo "Qloth MLX runtime installed to $DEST"
  exit 0
fi

WORK="${WORK:-$(mktemp -d)}"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

RPATH='$ORIGIN'
case "$BACKEND" in
  cuda)
    TC="${TC:-$WORK/cuda-build}"
    mkdir -p "$TC"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$TC" bin/micromamba
    MAMBA_ROOT_PREFIX="$TC/root" "$TC/bin/micromamba" create -y -p "$TC/env" -c conda-forge \
      cuda-version=12.8 cuda-nvcc cuda-cudart-dev libcublas-dev cuda-nvml-dev gcc=13 gxx=13 cmake ninja git patch patchelf
    E="$TC/env"
    export PATH="$E/bin:$PATH" CUDA_PATH="$E" CUDAToolkit_ROOT="$E"
    FLAGS=(-G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-86}"
      -DCMAKE_C_COMPILER="$E/bin/gcc" -DCMAKE_CXX_COMPILER="$E/bin/g++"
      -DCMAKE_CUDA_HOST_COMPILER="$E/bin/g++" -DCMAKE_CUDA_COMPILER="$E/bin/nvcc") ;;
  metal)
    RPATH='@loader_path'
    FLAGS=(-DGGML_METAL=ON) ;;
  rocm)
    ROCM_PATH="${ROCM_PATH:-$(hipconfig -R)}"
    HIP_ARCH="${HIP_ARCH:-$("$ROCM_PATH/bin/rocm_agent_enumerator" | grep -v gfx000 | sort -u | paste -sd, -)}"
    export ROCM_PATH HIP_PATH="$ROCM_PATH"
    FLAGS=(-DGGML_HIP=ON -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH"
      -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DGPU_TARGETS="${HIP_ARCH//,/;}") ;;
  vulkan) FLAGS=(-DGGML_VULKAN=ON) ;;
  sycl)   FLAGS=(-DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx) ;;
  cpu)    FLAGS=(-DGGML_METAL=OFF) ;;
  *) echo "ERROR: unknown BACKEND=$BACKEND" >&2; exit 2 ;;
esac

git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$WORK/src"
cd "$WORK/src"
for p in qloth_drafter_vocab_prune qloth_spec_trace qloth_keqv_kv_compress qloth_adaptive_nmax qloth_openai_harness qloth_longctx_vram qloth_speed_opt qloth_parallel_opt qloth_vram_breakthrough qloth_multi_backend; do
  patch -p1 --forward -i "$ROOT/patches/$p.patch"
done

# shellcheck disable=SC2086
cmake -S . -B build "${FLAGS[@]}" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH="$RPATH" ${QLOTH_CMAKE_ARGS:-}

cmake --build build -j "$JOBS" --target llama-server llama-completion llama-bench llama-quantize \
  llama-speculative-simple llama-cli llama-perplexity llama-batched-bench test-backend-ops

mkdir -p "$DEST"
cp -a build/bin/* "$DEST/"
if [[ "$BACKEND" == cuda ]]; then
  for l in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
    cp -L "$E/targets/x86_64-linux/lib/$l" "$DEST/"
  done
  for f in "$DEST"/*; do
    [[ -L "$f" ]] || ! file -b "$f" | grep -q ELF || "$E/bin/patchelf" --set-rpath '$ORIGIN' "$f"
  done
fi

# compares the device against the CPU reference; fails the build on a mismatch
TEST=("$DEST/test-backend-ops" -o FLASH_ATTN_EXT -p "hsk=640")
case "$BACKEND" in
  cuda) TEST+=(-b CUDA0) ;;  # fails without a usable GPU
  cpu)  TEST+=(-b CPU) ;;    # skipped by default
esac
"${TEST[@]}" > "$WORK/test.log" 2>&1 || { tail -n 40 "$WORK/test.log" >&2; exit 1; }
grep "tests passed" "$WORK/test.log" | grep -v " 0/0 " || echo "WARNING: no $BACKEND device that runs these kernels, they were not tested" >&2
echo "Qloth.cpp ($BACKEND) installed to $DEST"
