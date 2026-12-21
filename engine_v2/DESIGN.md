# Qloth-Engine v2 — Standalone Gemma-4 Custom Inference Runtime

**Qloth-Engine v2** breaks free from `llama.cpp` / GGUF layout constraints to push consumer 12 GB GPUs (RTX 3060 `sm_86`, 360 GB/s) and cloud GPUs (`sm_89` / `sm_90` / `sm_120`) close to physical hardware limits for **Gemma-4-12B-it (Dense)** and **Gemma-4-26B-A4B (MoE)**.

## Why Leave `llama.cpp` Constraints Behind?

| Bottleneck in `llama.cpp` | Physical Cost | Qloth-Engine v2 Solution |
|---|---|---|
| Linear chain draft only (`n_max=3`), no 12B drafter | 12B stuck at 36 tok/s despite 3 GiB free VRAM | **0µs Suffix-Automaton Prompt-Lookup + official `google/gemma-4-12B-it-assistant` (vp48k-pruned; custom EAGLE-3 only if it underperforms) + 16-Node Tree Verify** (single batched target pass, exact lossless output) |
| Whole-layer MoE offload (`--n-cpu-moe N` moves all 128 experts/layer to RAM) | `-20%` to `-30%` decode loss on 26B-A4B | **`.qloth` Expert-Independent Chunks + Cross-Layer LRU `ExpertHotCache` + Async PCIe Prefetch** |
| Generic `ggml` graph: 250–400 kernel launches/step + intermediate VRAM round-trips | `1.5–2.5 ms/step` launch overhead (`15–25%` on active 4B) | **Gemma-4 Fused CUDA Kernels (W4A16 GEMV, RMSNorm+QKV, `k_eq_v` FA, GeGLU) + segmented CUDA Graphs (static buckets, boundaries only at CPU-miss / expert-DMA points)** |
| Uniform KV dtype (`f16` or `q8_0` across entire context) | Forces early CPU offload at ≥32k | **`TieredKVCache`: `k_eq_v` `[V(512)\|K_R(128)]` + Hot FP16 Window (`W=256`) + Cold Group-128 Asymmetric INT4** |

## `.qloth` v2 Binary Format Specification

File layout: `header@0 (128B) | meta JSON@128 | tensor table@align64 | expert table@align64 (if any) | payload@align256`. Every tensor payload and every expert extent starts 256-aligned inside the payload region. All gap bytes are zero. `payload_offset + payload_size == file_size == real file size`.

### Header — 128 bytes, Python `"<8sIIIIIIQQQQQQQQQ24s"`
| off | type | field |
|---|---|---|
| 0 | char[8] | magic `QLOTHV2\0` |
| 8 | u32 | version = 2 |
| 12 | u32 | packing_revision = 1 |
| 16 | u32 | flags |
| 20 | u32 | header_size = 128 |
| 24 | u32 | tensor_entry_size = 128 |
| 28 | u32 | expert_entry_size = 128 |
| 32 | u64 | file_size |
| 40 | u64 | meta_json_offset (=128) |
| 48 | u64 | meta_json_size |
| 56 | u64 | tensor_table_offset (64-aligned) |
| 64 | u64 | tensor_count |
| 72 | u64 | expert_table_offset (64-aligned; 0 iff expert_count == 0) |
| 80 | u64 | expert_count |
| 88 | u64 | payload_offset (256-aligned) |
| 96 | u64 | payload_size |
| 104 | u8[24] | reserved, must be 0 |

Flags (unknown bits → reject): bit0 `KEQV_FUSED`, bit1 `EXPERT_INDEPENDENT` (iff expert_count>0), bit2 `W4A16_PACKED` (iff any W4A16 tensor/expert), bit3 `TIERED_KV_READY`, bit4 `GGML_PASSTHROUGH` (iff any dtype 4 tensor). Bits 1/2/4 are verified by the reader against content; bits 0/3 are derived by the packer only from validated source tensors/config (k_eq_v: config `attention_k_eq_v == true` AND every full_attention layer lacks `v_proj`; tiered: KEQV and global_head_dim 512 and rotary dim 128) and must also be recorded in meta JSON (`"attention_k_eq_v"`, `"global_head_dim"`, `"rotary_dim"`).

### TensorEntry — 128 bytes, Python `"<64sII4IIIQQI12s"`
| off | type | field |
|---|---|---|
| 0 | char[64] | name: UTF-8, 1..63 bytes, NUL-padded, byte 63 == 0, no NUL inside the name, all padding bytes 0, unique |
| 64 | u32 | dtype |
| 68 | u32 | ndim (1..4) |
| 72 | u32[4] | shape (row-major logical dims; dims ≥ ndim must be 0; dims < ndim must be > 0) |
| 88 | u32 | group_size (W4A16: 64 or 128; GGML passthrough: 256; else 0) |
| 92 | u32 | padded_cols (W4A16: round_up(shape[ndim-1], group_size); else == shape[ndim-1]) |
| 96 | u64 | offset (absolute, 256-aligned, inside payload region) |
| 104 | u64 | nbytes (must equal expected_nbytes exactly) |
| 112 | u32 | aux (GGML passthrough: ggml_type id; else 0) |
| 116 | u8[12] | reserved = 0 |

dtypes: `0 F32`, `1 F16`, `2 BF16` (nbytes = prod(shape)·elem), `3 W4A16` (ndim == 2 only), `4 GGML_PASSTHROUGH` (aux ∈ {16 IQ2_XXS: 66 B/256, 17 IQ2_XS: 74 B/256, 22 IQ2_S: 82 B/256}; innermost dim % 256 == 0; nbytes = prod(outer dims)·(cols/256)·block_bytes; raw bytes copied verbatim).

### W4A16 block layout (R rows, C logical cols, G group, P = round_up(C, G), NG = P/G)
- `[0, R·P/2)`: packed u32 LE words, row-major; row r word j (j < P/8) at byte `(r·P/8 + j)·4`; bits `4k..4k+3` of the word hold `q[r][8j+k]` (≡ byte-wise low nibble first).
- `scales_off = align_up(R·P/2, 64)`: R·NG f16 LE `scale[r][g]`.
- `zeros_off = scales_off + align_up(R·NG·2, 64)`: R·NG f16 LE `zero[r][g]`.
- `nbytes = zeros_off + R·NG·2`. Inter-section padding bytes are 0.
- Quantization (per row r, group g, valid cols `[gG, min((g+1)G, C))`): `lo,hi` = f32 min/max over valid elems; `zero_h = f16(lo)`; `scale_h = f16((hi-lo)/15)`; if `scale_h == 0`: all q = 0 (constant group); else `q = clip(rint((w - f32(zero_h)) / f32(scale_h)), 0, 15)` (round-half-even). Non-finite input → error.
- **Tail semantics**: nibbles for cols `C..P-1` MUST be 0 (reader/decoder rejects otherwise); they represent zero-padded weights that kernels MUST NOT multiply (kernels iterate logical cols or treat activation tail as 0). Dequant: `w = f32(q)·f32(scale_h) + f32(zero_h)` for c < C only.
- 704 and 2112 with G=64 have no tail; with G=128 they have a 64-col tail in the last group.

### ExpertEntry — 128 bytes, Python `"<IIIIIIIIQQQQQQQQ32s"` (single contiguous 256B-aligned extent per expert: gate+up+down incl. quant metadata)
| off | type | field |
|---|---|---|
| 0 | u32 | layer_id |
| 4 | u32 | expert_id |
| 8 | u32 | dtype (rev 1: 3 = W4A16 only) |
| 12 | u32 | group_size (64/128) |
| 16 | u32 | hidden (logical, e.g. 2816) |
| 20 | u32 | ffn (logical, e.g. 704) |
| 24 | u32 | hidden_padded = round_up(hidden, G) |
| 28 | u32 | ffn_padded = round_up(ffn, G) |
| 32 | u64 | extent_offset (absolute, 256-aligned) |
| 40 | u64 | extent_bytes (= down_off + down_bytes) |
| 48 | u64 | gate_off (relative, = 0) |
| 56 | u64 | gate_bytes (W4A16 block R=ffn, C=hidden) |
| 64 | u64 | up_off (relative, 256-aligned, = align256(gate_bytes)) |
| 72 | u64 | up_bytes (W4A16 block R=ffn, C=hidden) |
| 80 | u64 | down_off (relative, 256-aligned, = align256(up_off+up_bytes)) |
| 88 | u64 | down_bytes (W4A16 block R=hidden, C=ffn) |
| 96 | u8[32] | reserved = 0 |

Expert entries are sorted by (layer_id, expert_id) with no duplicates.

### Reader hardening (C++ `QlothFile` and Python `read_qloth`)
Before allocating anything sized from disk: actual file size via seek/stat; header fully read; magic/version/revision/entry sizes/reserved; `file_size` equality; checked u64 add/mul (no overflow) for every `offset + count·size`; region ordering `header < meta < tensor table < expert table < payload` non-overlapping and in bounds; alignment (tables 64, payload/tensors/extents 256); counts bounded by region bytes. Then read tables completely (short read → error), validate every entry (name rules, duplicates, dtype, ndim 1..4 / W4A16 ndim==2, shape zeros, group_size, padded_cols, expected nbytes, ranges inside payload), sort all payload ranges and reject overlaps, verify flag bits 1/2/4 vs content. Meta JSON must be valid UTF-8 (C++: no NUL, size-bounded; Python: json.loads).


## Module Layout (`engine_v2/`)

| Path | Contents |
|---|---|
| `include/qloth_format.hpp` | Hardened `.qloth` v2 reader (`QlothFile::open`: explicit LE decode, checked arithmetic, region/alignment/overlap/gap/tail/flag validation before allocation) + independent W4A16 disk-byte decoder `dequantize_w4a16` |
| `include/qloth_spec_tree.hpp` | `SuffixAutomatonLookup` (draft-free prompt/tool/generation lookup), `SpecTree` (≤16 nodes, `uint16_t anc_mask`, `positions = n_past + depth`), SWA-1024 ring helpers, `softcap` (`30·tanh(x/30)` before temperature/top-k/top-p), full-vocab draft mapping (`vp48k` never truncates the 262,144-way target), exact greedy verify, exact stochastic tree verify (`DraftMode::IidWithReplacement` = SpecInfer MSS, `WithoutReplacement` = recursive rejection sampling) sharing `node_acceptance_profile` with the analytic `exact_round_distribution`, `RoundTiming` (`committed_tokens / complete_round_ms`) |
| `include/qloth_expert_cache.hpp` | `VramSlotPool` (256 B-aligned slots), `ExpertHotCache` (`(layer, expert)` LRU, per-layer residency floors, pinning, fenced slot reuse, DMA-vs-CPU-GEMV `CostModel` gate, CPU fallback), `ZipfRouteGenerator`, `simulate_hot_cache` vs `simulate_whole_layer_offload` |
| `include/qloth_tiered_kv.hpp` | f16 helpers, proportional NEOX RoPE (pairs `(i, i+256)`, i<64 → spans `[0,64)`/`[256,320)`), `[V(512)\|K_R(128)]` k_eq_v store, GQA 16 (12B) / GQA 8 (26B), hot FP16 window + cold group-128 INT4 pages (C4 SoA layout), tree scratch + `commit_tree_path`, single-pass online softmax (`attend`) + double two-pass reference (`attend_reference`), `SWAKVCache` |
| `cuda/qloth_kernels.cu/.cuh` | W4A16 GEMV/GEMM `B∈{1,4,8,16}` (128-bit weight loads, smem activation tiles, weight reuse across tree tokens, tail-safe), RMSNorm `(1+w)` separate + fused into projection, GeGLU, split-K tiered k_eq_v flash decode (block = whole GQA group, cold/hot/tree tiles, `anc_mask`) + LSE merge, softcap, two-pass argmax |
| `cuda/qloth_graph_runner.cu/.cuh` | `SegmentedGraphRunner`: static buckets 1/4/8/16 with fixed device tables (masks, depths, expert slots, valid count), pinned staging ring, segments split at DMA-only (event-ordered, non-blocking) and CPU-fallback boundaries |
| `cuda/qloth_v2_cuda_bench.cu` + `qloth_bench_reference.hpp` | `qloth_v2_cuda_bench --mode parity\|roofline\|all [--json PATH] [--iters N] [--quick]`; parity vs CPU references (incl. `qloth_tiered_kv.hpp`), roofline JSON `{kernel,batch,rows,cols,group_size,us,gbps,pct_peak}` |
| `CMakeLists.txt` | CPU `test_engine_v2` always; CUDA (`80;86;89;90;120` default) `qloth_v2_cuda` + bench when `nvcc` is found; `ctest` runs both |
| `tools/pack_qloth.py` | C2 packer API (`quantize_w4a16`, `write_qloth` streaming writer, `read_qloth`), `--synthetic`, CLI front-end for the importers below |
| `tools/qloth_hf_import.py`, `tools/qloth_gguf_passthrough.py` | HF Safetensors streaming import (`--validate-config` dry run) and IQ2 GGUF byte passthrough |
| `tools/check_cuda_host_syntax.sh`, `tests/cuda_host_shim/` | Host-side g++ type check of all `.cu` files without CUDA; `emu/run_emulation.sh` runs the real kernels + graph runner + bench on CPU threads (slow, logic only) |
| `tests/test_engine_v2.cpp` (+ `test_*.hpp`), `tests/test_pack_qloth.py`, `tests/test_import.py` | CPU C++20 suite (<2 s) and pytest suite (<10 s); zero GPU |

### Local verification (no GPU)

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude tests/test_engine_v2.cpp -o /tmp/test_engine_v2 && /tmp/test_engine_v2
python -m pytest -q tests/
bash tools/check_cuda_host_syntax.sh
```
Real CUDA compilation, GPU parity, and roofline benchmarks are reproduced via `engine_v2/cuda/qloth_v2_cuda_bench.cu`.

### Import tools

`pack_qloth.py --hf-dir DIR --out FILE` reads Safetensors headers and streams
payloads from local shards. It validates descriptors, index membership and
recognized shapes, converts the text projections to W4A16, copies BF16 token
embeddings and preserves experts independently. `--group-size` accepts 64 or
128; `--max-layers` limits emitted layers; `--allow-unknown` preserves unknown
text tensors when their names fit the format. Non-text tensors are skipped.
Expert matrices accept either documented orientation, rejecting ambiguous
shapes. Full-attention V projections suppress the fused K/V flag.

`--iq2-gguf FILE --out FILE` imports GGUF v3 IQ2_XXS, IQ2_XS and IQ2_S
blocks without changing their bytes, and retains F32/F16 tensors. Unsupported
types are rejected unless `--iq2-skip-other` is supplied.


## Phase 2 — CUDA kernel optimisation (A100 baseline 8aba759 → this revision)

Baseline (A100, CUDA 13.0): `w4_gemv` 12B MLP-down 45.96 µs / 681.8 GB/s, `w4_gemm B=16` 318 µs, `flash_decode` GQA16 32k 228.8 µs (B=1) / 583.1 µs (B=4). The verified scalar kernels are kept verbatim as device oracles in `cuda/qloth_kernels_ref.cu` (`qloth::v2::cuda::ref::*`); `--mode parity` compares optimised vs. reference on the device (and on the CPU emulator) for every tile/chunk variant, next to the CPU double references.

| Kernel | Design | Threads/CTA | Acc/thread | Smem | Notes |
|---|---|---|---|---|---|
| `w4_gemv` (B=1) | warp-per-row streaming, no smem/barriers; RPW = 1/2/4 rows per warp chosen from `rows` (<1536 / <6144 / else) so 704-row MoE matrices launch 176+ CTAs; ping-pong register prefetch of the next 1024-col step; 4 independent FP32 dot chains; group factorisation `acc += s·Σ(q·a) + z·Σa` with Σa once per 32-col chunk shared by the RPW rows; activations straight from L1 (128-bit) | 64 | RPW (+4 chains) | 0 | exact nibble→FP32 via `(0x4B000000\|q) − 2^23` (FP32 twin of `0x6400\|q − 1024h`: no I2F/F2F, emulator-validated) |
| `w4_gemm` (B=4/8/16, fused norm B=1/4/8/16) | lane = 16-col chunk, RPW ∈ {1,2} rows/warp, B×512 FP32 activation tile in smem (`[lane][col][batch]`, stride 16·B+4 words ⇒ conflict-free 128-bit LDS), `w = fmaf(q,s,z)` exactly as ref, weights/meta loaded before staging | 128 | RPW·B ≤ 32 (was 64 → spill) | 2.6 / 8.7 / 16.9 / 33.3 KB (B=1/4/8/16) | rows < 2048 → RPW 1 (4 rows/CTA), else 2 (8 rows/CTA): 480 CTAs for 3840 rows |
| `flash_partial` | grid = (chunks, kv heads); **all nodes walk the chunk inside one CTA** (node loop outermost; chunk KV ≤ 90 KB stays in L2 ⇒ public KV read from DRAM once); cold tile (32 tokens = 10 KB nibbles + 2×320 B meta, all 16-B aligned, never straddles a page) staged once in smem with 128-bit loads, prefetched one tile ahead, scale/zero converted to FP32 at staging, reused by K phase and V phase; hot/tree keys read from global; per-node mask only matters for trailing tree slots | 256 | acc[G][2] = 32 + 64 K regs | 47.8 KB (static_assert ≤ 48 KB) | 4 barriers per tile (T0 reuse guard, T1 staged, T2 scores, T3 probs) |
| `flash_merge` | one CTA per (node, head); two thread groups over even/odd chunks, 128-bit loads, 4 in flight | 256 | 4 | 4 KB weights + 2 KB combine | replaces the serial one-dependent-load-per-chunk loop (the dominant 342-split cost) |

Split heuristic (`flash_decode_choose_chunk_keys`): ~2 CTAs/SM, ≤128 splits (64 if nodes > 4), ≥64 keys/split ⇒ 32k keys → 256-key chunks, ~114 splits (was 342 / 11.2 MB of partials). Public API (`w4_gemm`, `rmsnorm_w4_gemm`, `flash_decode`, …) is unchanged; additive entry points: `w4_gemm_ex` / `rmsnorm_w4_gemm_ex` (forced tile, used by parity), `flash_decode_partial` / `flash_decode_merge` (per-stage timing).

Tensor Cores: not implemented. `-DQLOTH_V2_MMA=ON` is only a reserved switch (defines `QLOTH_V2_MMA`; no code is compiled under it yet). On CUDA cores the B=4 flash target (≤250 µs) is bounded by FP32 FMA throughput (≈ 220 µs ideal at 100 % of peak), so it needs `mma.sync` m16n8k16 (M = 16 heads) in a later phase.

Bench telemetry (`--mode roofline|all --json`): original keys plus `stage1_us`, `stage2_us`, `tflops`, `nodes_per_s`, `dram_bytes_est`, `eff_gbps`; `*_ref` rows time the oracle kernels. `--tiny` shrinks shapes for emulator smoke tests.

Local verification: `bash tools/check_cuda_host_syntax.sh` (all `.cu`, `-Wall -Wextra -Wpedantic`), `bash tests/cuda_host_shim/emu/run_emulation.sh` (real kernels + ref + graph runner + bench on CPU threads, `-Werror`, ≈4 min for `--quick`, 100 % pass).
