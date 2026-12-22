# Qloth.cpp

**High-throughput, Elastic-VRAM inference engine for Gemma 4 MoE (`26B-A4B` / `Qloth-1 Aleph`) on consumer GPUs — built by [TwinFox Productions](https://huggingface.co/twinfox-productions).**

Qloth.cpp is a clean, surgical patch stack on top of [`llama.cpp b12845`](https://github.com/ggml-org/llama.cpp/releases/tag/b12845) paired with an offline MTP drafter vocabulary pruner, one build script for several hardware backends, an [MLX runtime](mlx/) with the same KV compression, and experimental standalone v2 kernels (`engine_v2`). It runs **unmodified GGUF models** up to **512k–1M context** with **8x parallel slots** and **live game-safe VRAM coexistence** on a single **12 GB consumer GPU (RTX 3060 `sm_86`)**.

> **Recommended Model:** [`twinfox-productions/Qloth-1-Aleph`](https://huggingface.co/twinfox-productions/Qloth-1-Aleph) | **GGUF + Pruned MTP Drafter:** [`twinfox-productions/Qloth-1-Aleph-GGUF`](https://huggingface.co/twinfox-productions/Qloth-1-Aleph-GGUF)

---

## Key Capabilities

- **On-the-Fly `Q4_0` / `Q8_0` FlashAttention MMA for Gemma 4 `k_eq_v` (`DKQ=640, DV=512`)**
  Exploits Gemma 4's global-layer `k_eq_v=True` + `partial_rotary_factor=0.25` to fold `K` and `V` into a single 640-dim KV buffer (`[V(512) | K_R(128)]`, `-37.5%` global KV), and adds native `Q4_0` / `Q8_0` dequant-in-register MMA FlashAttention kernels (`test-backend-ops 36/36 PASS` on `sm_86`).
- **CUDA VMM Elastic KV × MoE Unified Pool + Real-Time VRAM Governor**
  Replaces static KV/MoE allocation with CUDA Virtual Memory Management (`cuMemCreate` / `cuMemMap`) so KV cache and routed MoE expert hot-cache share one dynamic VRAM budget (`0–512k` or `0–1M` context without switching models). When another GPU workload (e.g., a game) allocates VRAM, the governor automatically shrinks the MoE hot-cache live and expands it back once VRAM frees up.
- **Pruned MTP Drafter + N-gram Speculative Cascade**
  Prunes the 262k Gemma 4 MTP `lm_head` down to `48k` / `64k` offline (`tools/prune_mtp_drafter.py`) for an `-81.5%` draft-head speedup with exact greedy parity, chained with `ngram-mod` speculative decoding (`--spec-type ngram-mod,draft-mtp`).
- **8x Parallel Slot Serving & OpenAI Agentic Harness**
  Unified KV pool (`-kvu`), prompt-cache checkpoints (`--ctx-checkpoints`), batched speculative decode budget (`QLOTH_SPEC_BATCH_BUDGET`), and hardened OpenAI tool-calling / streaming / `reasoning_content` / `reasoning_budget_tokens` compatibility (`17/17` harness checks PASS).

---

## Hardware Support

The features fall into two groups. The `k_eq_v` KV compression, pruned MTP drafter, speculative cascade and server work run on every llama.cpp backend (the MLX runtime has the KV compression only). **Elastic VMM KV/MoE and the VRAM governor are built on CUDA virtual memory and stay CUDA-only**; other backends use a static KV cache.

| Backend | `BACKEND=` | `k_eq_v` attention kernel | Verified so far |
|---|---|---|---|
| NVIDIA (Turing+) | `cuda` | MMA, `F16`/`Q8_0`/`Q4_0` | Kernel tests 36/36 and the default elastic server on an RTX 3060 |
| Any GPU via Vulkan | `vulkan` | generic FA shader, `F16`/`Q8_0`/`Q4_0` | Kernel tests 36/36 and the 26B model with MTP on an RTX 3060 (~45–50 tok/s on a short greedy prompt, static 32k). Kernel tests also 36/36 on Mesa llvmpipe in CI. AMD and Intel GPUs not run |
| CPU | `cpu` | generic | Kernel tests 36/36 and the 26B model with MTP (~20 tok/s on a Ryzen 5 5600G, same prompt) |
| AMD | `rocm` | tile, `F16` | **Attention sources compile only** (gfx1030 / 1100 / 1201 / 90a; no full build). The same tile kernel passes 36/36 when forced on an RTX 3060; not run on AMD hardware |
| Intel | `sycl` | tile, `F16` | **Compiles only.** Not run on Intel GPUs. On the SYCL OpenCL *CPU* device the kernel tests fail, for this kernel (0/12) and equally for the unmodified upstream tile kernels, so that device says nothing about correctness |
| Apple Silicon | `metal` | Metal FA kernels, all KV types | Kernel tests 36/36 in CI on a virtualized Apple GPU. No full model and no speed measured on a Mac; the M5 tensor kernels are not run |
| Apple Silicon | `mlx` | `mx.fast` attention | CI on a virtualized Apple GPU: logits match stock `mlx-lm`, and the `float16`/`bfloat16` error is the same as stock. No full model and no speed measured on a Mac |

`scripts/build.sh` ends by checking the kernels of the device it finds against the CPU reference and fails on a mismatch, so a build on untested hardware tells you whether that kernel is correct there.

---

## Patch Stack (`patches/`, applied in order on `llama.cpp b12845`)

| # | Patch | Summary |
|---|---|---|
| 1 | `qloth_drafter_vocab_prune.patch` | Loads vocabulary-pruned MTP drafters (`masked_embd_ordering` + EAGLE3 `d2t` remapping) |
| 2 | `qloth_spec_trace.patch` | Optional speculative decoding acceptance telemetry |
| 3 | `qloth_keqv_kv_compress.patch` | `QLOTH_KEQV=1`: 640-dim shared `K/V` compression for Gemma 4 global attention layers |
| 4 | `qloth_adaptive_nmax.patch` | Opt-in adaptive draft length (`--spec-draft-adaptive`, default OFF) |
| 5 | `qloth_openai_harness.patch` | OpenAI-compatible tool-call, streaming, and reasoning/thinking parser hardening |
| 6 | `qloth_longctx_vram.patch` | Long-context KV quantization (`QLOTH_SWA_KV_TYPE`) and VRAM-aware MoE hot-cache (`--moe-cache-mib`) |
| 7 | `qloth_speed_opt.patch` | Decode-path latency reductions, MTP budget alignment, and host-overhead cuts |
| 8 | `qloth_parallel_opt.patch` | High-concurrency slot scheduling, prefix-cache reuse, and `QLOTH_SPEC_BATCH_BUDGET` |
| 9 | `qloth_vram_breakthrough.patch` | On-the-fly `Q4_0`/`Q8_0` `DKQ=640` FlashAttention MMA, CUDA VMM Elastic KV × MoE Pool, Real-Time VRAM Governor, and Router-First MoE dispatch |
| 10 | `qloth_multi_backend.patch` | `DKQ=640` FlashAttention for Metal, ROCm and SYCL; CUDA-only hooks looked up through the backend registry so every backend builds and falls back to static KV; fixes an abort on CUDA when `k_eq_v` layers are left on the CPU (`-ngl` below the layer count) |

---

## Verified Benchmarks (RTX 3060 12 GB `sm_86`, Qloth-1 Aleph 25.2B-A4B IQ2)

| Scenario | Context / Slots | Measured Performance | Verification |
|---|---|---|---|
| **Unified Auto-Scale (`0–512k`)** | `524,288` ctx, `-np 8`, `q4_0` KV + `vp48k` MTP | **117–240+ tok/s** (up to **488 tok/s** on high-accept code/math) | OpenAI Harness **17/17 PASS**, 35k & 67k needle retrieval **PASS** |
| **Ultra-Long Auto-Scale (`0–1M`)** | `1,048,576` ctx (YaRN 4x), `-np 8`, `q4_0` KV + MTP | Runs on a single 12 GB GPU via CUDA VMM Elastic Pool | Live E2E verified |
| **Live Game Coexistence** | `524,288` ctx + external `1.5 GiB` GPU allocation | Automatic live MoE hot-cache shrink & post-exit expansion | Live VRAM Governor stress test **PASS** |
| **CUDA Kernel Parity** | `test-backend-ops -o FLASH_ATTN_EXT -b CUDA0 -p "hsk=640"` | `F16` + `Q8_0` + `Q4_0` MMA kernels | **36/36 PASS** |

Architecture and design notes (Gemma 4 `k_eq_v` KV compression & engine stack) are in [`docs/`](docs/). CPU micro-benchmarks for the experimental standalone `engine_v2` are documented in [`engine_v2/CPU_BENCHMARKS.md`](engine_v2/CPU_BENCHMARKS.md).

---

## Quick Start

### 1. Build

`scripts/build.sh` clones `llama.cpp b12845`, applies all 10 patches, builds the chosen backend and runs `test-backend-ops`. The CUDA build needs no system toolkit: it bootstraps a temporary `micromamba` environment (`nvcc 12.8` + `gcc 13`) and bundles the runtime libraries.

```bash
# RTX 3060 / 30xx (sm_86) -> ./bin/qloth-engine-b12845
CUDA_ARCH=86 bash scripts/build.sh

# RTX 40xx / L4 (sm_89)
CUDA_ARCH=89 bash scripts/build.sh

# Other hardware -> ./bin/qloth-engine-b12845-<backend>
BACKEND=vulkan bash scripts/build.sh   # any GPU
BACKEND=rocm   bash scripts/build.sh   # AMD (HIP_ARCH=gfx1100 to cross-build)
BACKEND=sycl   bash scripts/build.sh   # Intel (source oneAPI setvars.sh first)
BACKEND=metal  bash scripts/build.sh   # Apple Silicon
BACKEND=mlx    bash scripts/build.sh   # Apple Silicon, MLX runtime (see mlx/README.md)
```

Without `BACKEND`, the script builds `cuda` (`metal` on macOS).

### 2. Launch the Auto-Scale OpenAI-Compatible Server

```bash
# Default: Elastic VMM Auto-Scale (0–512k context, 8 parallel slots, game-safe VRAM governor)
bash scripts/serve.sh \
  --model /path/to/Qloth-1-Aleph.gguf \
  --draft /path/to/mtp-gemma-4-26B-A4B-it-Q8_0-vp48k.gguf

# 1M context mode (YaRN 4x auto-enabled)
bash scripts/serve.sh \
  --model /path/to/Qloth-1-Aleph.gguf \
  --draft /path/to/mtp-gemma-4-26B-A4B-it-Q8_0-vp48k.gguf \
  --ctx 1048576

# Extra-gentle game-coexistence mode (1.5 GiB VRAM margin, low CPU priority)
bash scripts/serve.sh \
  --model /path/to/Qloth-1-Aleph.gguf \
  --draft /path/to/mtp-gemma-4-26B-A4B-it-Q8_0-vp48k.gguf \
  --game
```

`serve.sh` uses the engine it finds in `bin/`; pass `--backend vulkan` (etc.) to choose. Off CUDA it starts with a static KV cache and lets llama.cpp's `--fit` place layers, `--elastic` is an error and `--game` is ignored.

### 3. Prune an Official Gemma 4 MTP Drafter (Optional)

Pre-pruned `mtp-gemma-4-26B-A4B-it-Q8_0-vp48k.gguf` (220 MB) is provided alongside [`twinfox-productions/Qloth-1-Aleph-GGUF`](https://huggingface.co/twinfox-productions/Qloth-1-Aleph-GGUF). To prune your own:

```bash
python3 tools/prune_mtp_drafter.py --help
```

---

## Key Environment Variables

`QLOTH_ELASTIC_*` and `QLOTH_VRAM_GOVERNOR` apply to CUDA only.

| Variable | Default (Elastic) | Purpose |
|---|---:|---|
| `QLOTH_KEQV` | `1` | Enable Gemma 4 640-dim `k_eq_v` global KV compression |
| `QLOTH_ELASTIC_KV` | `1` | Enable CUDA VMM on-demand elastic KV allocation |
| `QLOTH_ELASTIC_MOE` | `1` | Enable CUDA VMM dynamic MoE expert hot-cache (`--moe-cache-mib -1`) |
| `QLOTH_VRAM_GOVERNOR` | `1` | Monitor live GPU free VRAM and auto-shrink/expand MoE hot-cache |
| `QLOTH_SWA_KV_TYPE` | `q4_0` | Sliding-window attention KV cache precision (`q4_0` / `q8_0` / `f16`) |
| `QLOTH_MOE_CACHE_MARGIN_MIB` | `1024` | Free VRAM headroom reserved for desktop / games (`1536` with `--game`) |
| `QLOTH_MOE_MAX_BATCH` | `128` | Max batch size routed through GPU hot-cache before streaming |
| `QLOTH_SPEC_BATCH_BUDGET` | `128` | Token budget for parallel speculative verification |

---

## Repository Layout

```text
Qloth.cpp/
├── patches/                 # 10 surgical patches against llama.cpp b12845
├── scripts/
│   ├── build.sh             # Build for one backend + kernel verification
│   ├── serve.sh             # Auto-Scale Elastic VMM / static server launcher
│   └── validate_serve.py    # End-to-end latency & peak VRAM validator
├── mlx/                     # MLX runtime: k_eq_v KV compression on top of mlx-lm
├── tools/
│   ├── prune_mtp_drafter.py # Offline MTP drafter vocabulary pruner (262k -> 48k/64k)
│   ├── keqv_logit_parity.cpp
│   ├── verify_keqv_kv_compress.py
│   └── replay_adaptive_nmax.py
├── docs/                    # Architecture & design notes (`keqv_kv_compress_design.md`, `qloth_engine_stack.md`)
├── engine_v2/               # Experimental standalone Gemma 4 inference kernels
└── experimental/nvme_pod/   # Experimental NVMe N-gram PoC
```

---

## License & Acknowledgments

- **License:** [MIT](LICENSE)
- Built upon [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) and designed for [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) and [`twinfox-productions/Qloth-1-Aleph`](https://huggingface.co/twinfox-productions/Qloth-1-Aleph).
