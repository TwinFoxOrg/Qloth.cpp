// Qloth-Engine v2 -- scalar REFERENCE kernels (the verified 8aba759 implementations).
//
// These are the correctness oracles for the optimised kernels in qloth_kernels.cu: the bench's
// `--mode parity` runs optimised-vs-reference on the device (and on the CPU emulator) next to the
// CPU double-precision references. They are deliberately kept equivalent to the first A100-verified
// version (CTest 2/2 on CUDA 13.0): do NOT optimise them.
//
// Public entry points live in namespace qloth::v2::cuda::ref (qloth_kernels_ref.cuh).

#include "qloth_kernels_ref.cuh"

#include <algorithm>
#include <cstdint>

namespace qloth::v2::cuda::ref {
namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;
constexpr unsigned int kFullMask = 0xffffffffu;

// ---------------------------------------------------------------------------
// Small device helpers.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float half_bits_to_float(unsigned int bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xffffu)));
}

__device__ __forceinline__ unsigned int float_to_half_bits(float value) {
    return static_cast<unsigned int>(__half_as_ushort(__float2half_rn(value)));
}

__device__ __forceinline__ float negative_infinity() {
    return __int_as_float(static_cast<int>(0xff800000u));
}

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

__device__ __forceinline__ float warp_sum(float value) {
    for (int delta = 16; delta > 0; delta >>= 1) {
        value += __shfl_xor_sync(kFullMask, value, delta);
    }
    return value;
}

__device__ __forceinline__ float warp_max(float value) {
    for (int delta = 16; delta > 0; delta >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(kFullMask, value, delta));
    }
    return value;
}

// Gemma-4 RMSNorm element: (x * inv_rms) * (1 + w). One definition shared by the
// separate and the fused kernel so both round identically.
__device__ __forceinline__ unsigned int rmsnorm_to_half_bits(float x, float inv_rms, float w) {
    return float_to_half_bits((x * inv_rms) * (1.0f + w));
}

// 1 / sqrt(mean(x^2) + eps) for one row, computed by one converged warp.
// Both RMSNorm kernels call this with identical arguments => identical bits.
__device__ __forceinline__ float warp_inv_rms(const __half* x, int n, int lane, float eps) {
    float sum_sq = 0.0f;
    const bool vec = ((n & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
    if (vec) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (int i = lane; i < (n >> 3); i += 32) {
            const uint4 v = x4[i];
            const unsigned int words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float lo = half_bits_to_float(words[k]);
                const float hi = half_bits_to_float(words[k] >> 16);
                sum_sq = fmaf(lo, lo, sum_sq);
                sum_sq = fmaf(hi, hi, sum_sq);
            }
        }
    } else {
        for (int i = lane; i < n; i += 32) {
            const float v = __half2float(x[i]);
            sum_sq = fmaf(v, v, sum_sq);
        }
    }
    sum_sq = warp_sum(sum_sq);
    return rsqrtf(sum_sq / static_cast<float>(n) + eps);
}

// Loads halves [start, start + 8) of `base` as raw 16-bit patterns; entries at or
// beyond `limit` are zero. vec_ok promises 16-byte alignment and start + 8 <= limit
// whenever start < limit.
__device__ __forceinline__ void load_halves8(const __half* base, int start, int limit, bool vec_ok,
                                             unsigned int (&bits)[8]) {
    if (start >= limit) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            bits[e] = 0u;
        }
        return;
    }
    if (vec_ok) {
        const uint4 v = *reinterpret_cast<const uint4*>(base + start);
        bits[0] = v.x & 0xffffu;
        bits[1] = v.x >> 16;
        bits[2] = v.y & 0xffffu;
        bits[3] = v.y >> 16;
        bits[4] = v.z & 0xffffu;
        bits[5] = v.z >> 16;
        bits[6] = v.w & 0xffffu;
        bits[7] = v.w >> 16;
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            bits[e] = (start + e < limit) ? static_cast<unsigned int>(__half_as_ushort(base[start + e])) : 0u;
        }
    }
}

// ---------------------------------------------------------------------------
// W4A16 GEMV / GEMM (B = 1, 4, 8, 16 activation rows share each dequantised weight).
//
// Block: 8 warps. A warp owns RPW consecutive output rows (RPW = 1/2/4 for B = 1/4/8..16).
// Columns are processed in tiles of 1024. Per tile the block stages B x 1024 FP16
// activations in shared memory (zero beyond `cols`), then lane l of each warp loads
// one 128-bit word (32 nibbles = columns tile + 32 l .. +31) of each of its rows and
// applies every dequantised weight to all B activations (fp32 FMA).
//
// Shared layout: act[b][chunk 0..31][17 words], 16 words = 32 halves of the chunk, +1 pad
// word so lane-strided reads (stride 17 words) hit 32 distinct banks.
// Tail columns: chunks starting at or beyond `cols` are skipped; the partial chunk (only
// when cols % 32 != 0) multiplies its q = 0 tail by a zero-filled activation.
// ---------------------------------------------------------------------------
constexpr int kW4Warps = kWarpsPerBlock;
constexpr int kW4TileCols = 1024;
constexpr int kW4ChunkCols = 32;
constexpr int kW4ChunkWords = kW4ChunkCols / 2;
constexpr int kW4ChunkStride = kW4ChunkWords + 1;
constexpr int kW4ChunksPerTile = kW4TileCols / kW4ChunkCols;
constexpr int kW4ActWords = kW4ChunksPerTile * kW4ChunkStride;  // 544 words per batch row
constexpr int kW4ItemsPerRow = kW4TileCols / 8;                 // 8-half staging items

template <int B>
struct W4Config {
    static constexpr int kRowsPerWarp = B >= 8 ? 4 : (B >= 4 ? 2 : 1);
    static constexpr int kRowsPerBlock = kRowsPerWarp * kW4Warps;
};

template <int B, bool kFuseNorm>
__device__ __forceinline__ void w4_stage_tile(const __half* x, const __half* norm_weight,
                                              const float* inv_rms, unsigned int* act, int tile,
                                              int cols, int tid) {
    const bool x_vec = ((cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
    bool w_vec = false;
    if constexpr (kFuseNorm) {
        w_vec = ((cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(norm_weight) & 15u) == 0);
    }
    for (int item = tid; item < B * kW4ItemsPerRow; item += kThreads) {
        const int b = item / kW4ItemsPerRow;
        const int c8 = item % kW4ItemsPerRow;
        const int col = tile + c8 * 8;
        unsigned int xb[8];
        load_halves8(x + static_cast<size_t>(b) * cols, col, cols, x_vec, xb);
        if constexpr (kFuseNorm) {
            unsigned int wb[8];
            load_halves8(norm_weight, col, cols, w_vec, wb);
            const float inv = inv_rms[b];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                xb[e] = (col + e < cols)
                            ? rmsnorm_to_half_bits(half_bits_to_float(xb[e]), inv, half_bits_to_float(wb[e]))
                            : 0u;
            }
        }
        unsigned int* dst = act + b * kW4ActWords + (c8 >> 2) * kW4ChunkStride + (c8 & 3) * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst[k] = xb[2 * k] | (xb[2 * k + 1] << 16);
        }
    }
}

template <int B, bool kFuseNorm>
__device__ __forceinline__ void w4a16_body(const W4Matrix& w, const __half* x, const __half* norm_weight,
                                           __half* y, float eps, unsigned int* act, float* inv_rms) {
    constexpr int RPW = W4Config<B>::kRowsPerWarp;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (kFuseNorm) {
        // Statistics once per block (not per output row); normalisation is applied while staging.
        for (int b = warp; b < B; b += kW4Warps) {
            const float inv = warp_inv_rms(x + static_cast<size_t>(b) * w.cols, w.cols, lane, eps);
            if (lane == 0) {
                inv_rms[b] = inv;
            }
        }
        __syncthreads();
    }

    const int row_base = (static_cast<int>(blockIdx.x) * kW4Warps + warp) * RPW;
    const int groups = w.padded_cols >> w.group_shift;
    const size_t row_bytes = static_cast<size_t>(w.padded_cols) >> 1;  // multiple of 32 B

    const unsigned char* row_ptr[RPW];
    int meta_row[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = imin(row_base + r, w.rows - 1);  // rows past the end re-read the last row, never stored
        row_ptr[r] = w.packed + static_cast<size_t>(row) * row_bytes + 16 * lane;
        meta_row[r] = row * groups;
    }

    float acc[RPW][B];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            acc[r][b] = 0.0f;
        }
    }

    for (int tile = 0; tile < w.padded_cols; tile += kW4TileCols) {
        w4_stage_tile<B, kFuseNorm>(x, norm_weight, inv_rms, act, tile, w.cols, tid);
        __syncthreads();

        const int col0 = tile + lane * kW4ChunkCols;
        if (col0 < w.cols) {
            const int group = col0 >> w.group_shift;
            unsigned int words[RPW][4];
            float scale[RPW];
            float zero[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint4 packed = *reinterpret_cast<const uint4*>(row_ptr[r] + (tile >> 1));
                words[r][0] = packed.x;
                words[r][1] = packed.y;
                words[r][2] = packed.z;
                words[r][3] = packed.w;
                scale[r] = __half2float(w.scales[meta_row[r] + group]);
                zero[r] = __half2float(w.zeros[meta_row[r] + group]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
#pragma unroll
                for (int m = 0; m < 8; m += 2) {
                    float w0[RPW];
                    float w1[RPW];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        const float q0 = static_cast<float>((words[r][k] >> (4 * m)) & 15u);
                        const float q1 = static_cast<float>((words[r][k] >> (4 * m + 4)) & 15u);
                        w0[r] = fmaf(q0, scale[r], zero[r]);
                        w1[r] = fmaf(q1, scale[r], zero[r]);
                    }
                    const int word_in_chunk = 4 * k + (m >> 1);
#pragma unroll
                    for (int b = 0; b < B; ++b) {
                        const unsigned int packed_act = act[b * kW4ActWords + lane * kW4ChunkStride + word_in_chunk];
                        const float a0 = half_bits_to_float(packed_act);
                        const float a1 = half_bits_to_float(packed_act >> 16);
#pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            acc[r][b] = fmaf(w0[r], a0, acc[r][b]);
                            acc[r][b] = fmaf(w1[r], a1, acc[r][b]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float sum = warp_sum(acc[r][b]);  // all 32 lanes participate
            if (lane == 0 && row_base + r < w.rows) {
                y[static_cast<size_t>(b) * w.rows + row_base + r] = __float2half_rn(sum);
            }
        }
    }
}

// grid = ceil(rows / (8 * RPW)), block = 256, static smem = B * 544 * 4 bytes (<= 34816).
template <int B>
__global__ void __launch_bounds__(kThreads) w4_gemm_kernel(W4Matrix w, const __half* x, __half* y) {
    __shared__ unsigned int act[B * kW4ActWords];
    w4a16_body<B, false>(w, x, nullptr, y, 0.0f, act, nullptr);
}

// Same grid/block; smem additionally holds B per-row inverse RMS values.
template <int B>
__global__ void __launch_bounds__(kThreads)
    w4_rmsnorm_gemm_kernel(W4Matrix w, const __half* x, const __half* norm_weight, __half* y, float eps) {
    __shared__ unsigned int act[B * kW4ActWords];
    __shared__ float inv_rms[B];
    w4a16_body<B, true>(w, x, norm_weight, y, eps, act, inv_rms);
}

// ---------------------------------------------------------------------------
// Tiered k_eq_v flash decode, split-K.
//
// Kernel 1 (flash_partial_kernel<G>): grid = (num_chunks, n_kv_heads, nodes), block = 256.
// A block owns ALL G = 16 / n_kv_heads q heads of its kv head and one contiguous chunk of
// keys of one tree node, so every key is read once per kv head. Keys are processed in
// tiles of 32:
//   A. warp w scores keys 4w..4w+3 for all G heads; lane l owns query/key dims
//      {128 j + 4 l + e}; K is rebuilt from [V | K_R] with the two rotated spans
//      ([0,64) <- K_R[0:64], [256,320) <- K_R[64:128]); cold keys are dequantised
//      straight from the page. 4 key partials are reduced across the warp with 6 shuffles.
//   B. warp w updates the online softmax (m, l) of heads w, w+8; lane = key in the tile.
//   C. thread t accumulates dims (2t, 2t+1) of V for all G heads: acc[G][2] in registers.
// The block writes (m, l, acc[512]) per head to the split-K workspace.
// Kernel 2 (flash_merge_kernel) merges chunks with log-sum-exp into FP16 output.
//
// Shared memory (G = 16): q 32 KB + scores 2 KB + probabilities 2.5 KB + scale 64 B = ~37 KB.
// ---------------------------------------------------------------------------
constexpr int kFlashTileKeys = 32;
// Phase-A lane dims are {128 j + 4 lane + e}; the rotated K spans [0, 64) and [256, 320) therefore
// fall into segments j = 0 and j = kRotOffset2 / kKVGroup = 2, for lanes < kRotSpan / 4 = 16.
constexpr int kRotSegment0 = 0;
constexpr int kRotSegment1 = kRotOffset2 / kKVGroup;
constexpr int kRotLanes = kRotSpan / 4;
static_assert(kRotOffset2 % kKVGroup == 0 && kRotSegment1 == 2, "second rotated span must start a 128-dim segment");
static_assert(kRotSpan % 4 == 0 && kRotLanes <= 32, "rotated span must be covered by whole lanes");
constexpr int kFlashKeysPerWarp = kFlashTileKeys / kWarpsPerBlock;  // 4
constexpr int kFlashLaneDims = kHeadDim / 32;                        // 16 dims per lane in phase A

struct FlashArgs {
    const unsigned char* cold;
    const __half* hot;
    const __half* tree;
    const __half* q;
    const uint16_t* masks;
    const int* valid_nodes;
    float2* ws_ml;
    float* ws_acc;
    float scale;
    int cold_stride_pages;
    int n_cold_keys;
    int n_public_keys;  // cold + hot
    int n_keys;         // public + tree slots
    int hot_stride_tokens;
    int chunk_keys;
    int num_chunks;
};

// Bit i set iff key k0 + i of this tile is attended: public keys always, tree keys by mask.
__device__ __forceinline__ unsigned int flash_tile_bits(int k0, int k_end, int n_public, unsigned int tree_mask) {
    const int n = imin(kFlashTileKeys, k_end - k0);
    const int pub = imax(0, imin(n, n_public - k0));
    unsigned int bits = pub >= 32 ? 0xffffffffu : ((1u << pub) - 1u);
    const int tree_n = n - pub;
    if (tree_n > 0) {
        const int first_slot = k0 + pub - n_public;  // 0..15
        const unsigned int selected = (tree_mask >> first_slot) & ((1u << tree_n) - 1u);
        bits |= selected << pub;
    }
    return bits;
}

// Phase A: the 16 K coordinates {128 j + 4 lane + e} of one key for this lane.
__device__ __forceinline__ void flash_load_k(const FlashArgs& a, int kv, int key, int lane,
                                             float (&k_out)[kFlashLaneDims]) {
    if (key < a.n_cold_keys) {
        const int page = key >> 8;
        const int token = key & (kPageTokens - 1);
        const unsigned char* page_ptr =
            a.cold + (static_cast<size_t>(kv) * a.cold_stride_pages + page) * kKVPageBytes;
        const unsigned char* row = page_ptr + static_cast<size_t>(token) * kColdTokenBytes;
        const unsigned short* scales = reinterpret_cast<const unsigned short*>(page_ptr + kColdNibbleBytes) +
                                       token * kKVGroupsPerToken;
        const unsigned short* zeros =
            reinterpret_cast<const unsigned short*>(page_ptr + kColdNibbleBytes + kColdMetaBytes) +
            token * kKVGroupsPerToken;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool from_kr = lane < kRotLanes && (j == kRotSegment0 || j == kRotSegment1);
            const int group = from_kr ? kKVGroupsPerToken - 1 : j;  // last group = the K_R values
            // K_R[0:64] starts at value index 512, K_R[64:128] at 512 + 64; two values per byte.
            const int byte_offset = from_kr ? ((kHeadDim + (j == kRotSegment1 ? kRotSpan : 0)) / 2 + 2 * lane)
                                            : (kKVGroup / 2 * j + 2 * lane);
            const unsigned int two_bytes = *reinterpret_cast<const unsigned short*>(row + byte_offset);
            const float scale = half_bits_to_float(scales[group]);
            const float zero = half_bits_to_float(zeros[group]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                k_out[4 * j + e] = fmaf(static_cast<float>((two_bytes >> (4 * e)) & 15u), scale, zero);
            }
        }
    } else {
        const __half* row;
        if (key < a.n_public_keys) {
            row = a.hot + (static_cast<size_t>(kv) * a.hot_stride_tokens + (key - a.n_cold_keys)) * kKVStride;
        } else {
            row = a.tree + (static_cast<size_t>(kv) * kMaxTreeNodes + (key - a.n_public_keys)) * kKVStride;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool from_kr = lane < kRotLanes && (j == kRotSegment0 || j == kRotSegment1);
            const int offset = from_kr ? (kHeadDim + (j == kRotSegment1 ? kRotSpan : 0) + 4 * lane)
                                       : (kKVGroup * j + 4 * lane);
            const uint2 v = *reinterpret_cast<const uint2*>(row + offset);
            k_out[4 * j + 0] = half_bits_to_float(v.x);
            k_out[4 * j + 1] = half_bits_to_float(v.x >> 16);
            k_out[4 * j + 2] = half_bits_to_float(v.y);
            k_out[4 * j + 3] = half_bits_to_float(v.y >> 16);
        }
    }
}

// Phase C: V coordinates (2 tid, 2 tid + 1) of one key.
__device__ __forceinline__ void flash_load_v(const FlashArgs& a, int kv, int key, int tid, float& v0, float& v1) {
    if (key < a.n_cold_keys) {
        const int page = key >> 8;
        const int token = key & (kPageTokens - 1);
        const unsigned char* page_ptr =
            a.cold + (static_cast<size_t>(kv) * a.cold_stride_pages + page) * kKVPageBytes;
        const unsigned int packed = page_ptr[static_cast<size_t>(token) * kColdTokenBytes + tid];
        const int group = tid >> 6;  // dims 2 tid, 2 tid + 1 share group (2 tid) / 128
        const float scale = half_bits_to_float(
            reinterpret_cast<const unsigned short*>(page_ptr + kColdNibbleBytes)[token * kKVGroupsPerToken + group]);
        const float zero = half_bits_to_float(
            reinterpret_cast<const unsigned short*>(page_ptr + kColdNibbleBytes + kColdMetaBytes)
                [token * kKVGroupsPerToken + group]);
        v0 = fmaf(static_cast<float>(packed & 15u), scale, zero);
        v1 = fmaf(static_cast<float>((packed >> 4) & 15u), scale, zero);
    } else {
        const __half* row;
        if (key < a.n_public_keys) {
            row = a.hot + (static_cast<size_t>(kv) * a.hot_stride_tokens + (key - a.n_cold_keys)) * kKVStride;
        } else {
            row = a.tree + (static_cast<size_t>(kv) * kMaxTreeNodes + (key - a.n_public_keys)) * kKVStride;
        }
        const unsigned int pair = *reinterpret_cast<const unsigned int*>(row + 2 * tid);
        v0 = half_bits_to_float(pair);
        v1 = half_bits_to_float(pair >> 16);
    }
}

// Sums 4 per-lane partials (one per key) across the warp with 6 shuffles instead of 20.
// Afterwards lane l with (l & 7) == 0 holds the total of key 2 * ((l >> 4) & 1) + ((l >> 3) & 1).
__device__ __forceinline__ float flash_reduce4(float a0, float a1, float a2, float a3, int lane) {
    const bool hi16 = (lane & 16) != 0;
    const float r0 = (hi16 ? a2 : a0) + __shfl_xor_sync(kFullMask, hi16 ? a0 : a2, 16);
    const float r1 = (hi16 ? a3 : a1) + __shfl_xor_sync(kFullMask, hi16 ? a1 : a3, 16);
    const bool hi8 = (lane & 8) != 0;
    float v = (hi8 ? r1 : r0) + __shfl_xor_sync(kFullMask, hi8 ? r0 : r1, 8);
    v += __shfl_xor_sync(kFullMask, v, 4);
    v += __shfl_xor_sync(kFullMask, v, 2);
    v += __shfl_xor_sync(kFullMask, v, 1);
    return v;
}

template <int G>
__global__ void __launch_bounds__(kThreads) flash_partial_kernel(FlashArgs a) {
    static_assert(G == 8 || G == 16, "GQA group must be 8 or 16");
    constexpr int kHeadsPerWarp = G / kWarpsPerBlock;  // 1 or 2
    constexpr int kProbStride = G + 4;                 // keeps float4 alignment, spreads banks

    __shared__ __align__(16) float s_q[G * kHeadDim];
    __shared__ float s_scores[G * kFlashTileKeys];
    __shared__ __align__(16) float s_prob[kFlashTileKeys * kProbStride];
    __shared__ float s_rescale[G];

    const int chunk = static_cast<int>(blockIdx.x);
    const int kv = static_cast<int>(blockIdx.y);
    const int node = static_cast<int>(blockIdx.z);
    if (a.valid_nodes != nullptr && node >= *a.valid_nodes) {
        return;  // block-uniform, before any barrier
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = negative_infinity();

    const __half* q_group = a.q + (static_cast<size_t>(node) * kQHeads + static_cast<size_t>(kv) * G) * kHeadDim;
    for (int i = tid; i < G * kHeadDim; i += kThreads) {
        s_q[i] = __half2float(q_group[i]);
    }

    const unsigned int tree_mask = a.masks[node];
    const int k_begin = chunk * a.chunk_keys;
    const int k_end = imin(k_begin + a.chunk_keys, a.n_keys);

    float run_max[kHeadsPerWarp];
    float run_sum[kHeadsPerWarp];
#pragma unroll
    for (int r = 0; r < kHeadsPerWarp; ++r) {
        run_max[r] = neg_inf;
        run_sum[r] = 0.0f;
    }
    float acc[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc[h][0] = 0.0f;
        acc[h][1] = 0.0f;
    }
    __syncthreads();  // s_q ready

    for (int k0 = k_begin; k0 < k_end; k0 += kFlashTileKeys) {
        const unsigned int bits = flash_tile_bits(k0, k_end, a.n_public_keys, tree_mask);
        if (bits == 0u) {
            continue;  // uniform: no visible key in this tile (pure tree region)
        }

        // ---- Phase A: scores S[h][key] for the 4 keys owned by this warp ----
        const int key_base = warp * kFlashKeysPerWarp;
        const unsigned int warp_bits = (bits >> key_base) & 0xfu;
        if (warp_bits == 0u) {
            for (int idx = lane; idx < kFlashKeysPerWarp * G; idx += 32) {
                s_scores[(idx / kFlashKeysPerWarp) * kFlashTileKeys + key_base + (idx % kFlashKeysPerWarp)] = neg_inf;
            }
        } else {
            float k_regs[kFlashKeysPerWarp][kFlashLaneDims];
#pragma unroll
            for (int r = 0; r < kFlashKeysPerWarp; ++r) {
                if ((warp_bits >> r) & 1u) {
                    flash_load_k(a, kv, k0 + key_base + r, lane, k_regs[r]);
                } else {
#pragma unroll
                    for (int d = 0; d < kFlashLaneDims; ++d) {
                        k_regs[r][d] = 0.0f;
                    }
                }
            }
#pragma unroll 2
            for (int h = 0; h < G; ++h) {
                const float4* q_row = reinterpret_cast<const float4*>(s_q + h * kHeadDim);
                float partial[kFlashKeysPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 qv = q_row[32 * j + lane];
#pragma unroll
                    for (int r = 0; r < kFlashKeysPerWarp; ++r) {
                        partial[r] = fmaf(qv.x, k_regs[r][4 * j + 0], partial[r]);
                        partial[r] = fmaf(qv.y, k_regs[r][4 * j + 1], partial[r]);
                        partial[r] = fmaf(qv.z, k_regs[r][4 * j + 2], partial[r]);
                        partial[r] = fmaf(qv.w, k_regs[r][4 * j + 3], partial[r]);
                    }
                }
                const float total = flash_reduce4(partial[0], partial[1], partial[2], partial[3], lane);
                if ((lane & 7) == 0) {
                    const int r = 2 * ((lane >> 4) & 1) + ((lane >> 3) & 1);
                    s_scores[h * kFlashTileKeys + key_base + r] = ((warp_bits >> r) & 1u) ? total * a.scale : neg_inf;
                }
            }
        }
        __syncthreads();

        // ---- Phase B: online softmax; warp w handles heads w, w + 8; lane = key in tile ----
#pragma unroll
        for (int r = 0; r < kHeadsPerWarp; ++r) {
            const int h = warp + kWarpsPerBlock * r;
            const float s = s_scores[h * kFlashTileKeys + lane];
            const float tile_max = warp_max(s);
            const float m_old = run_max[r];
            const float m_new = fmaxf(m_old, tile_max);
            float rescale = 1.0f;
            float p = 0.0f;
            if (m_new != neg_inf) {  // otherwise nothing visible yet: p = 0, acc stays 0 (no NaN from inf - inf)
                rescale = (m_old == neg_inf) ? 0.0f : expf(m_old - m_new);
                p = (s == neg_inf) ? 0.0f : expf(s - m_new);
            }
            run_sum[r] = run_sum[r] * rescale + warp_sum(p);
            run_max[r] = m_new;
            s_prob[lane * kProbStride + h] = p;
            if (lane == 0) {
                s_rescale[h] = rescale;
            }
        }
        __syncthreads();

        // ---- Phase C: acc[h][2t..2t+1] = acc * rescale + sum_key p[key][h] * V[key][2t..2t+1] ----
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float rescale = s_rescale[h];
            acc[h][0] *= rescale;
            acc[h][1] *= rescale;
        }
#pragma unroll 2
        for (int kk = 0; kk < kFlashTileKeys; ++kk) {
            if (((bits >> kk) & 1u) == 0u) {
                continue;  // uniform: key masked out / beyond the chunk
            }
            float v0;
            float v1;
            flash_load_v(a, kv, k0 + kk, tid, v0, v1);
            const float4* p_row = reinterpret_cast<const float4*>(s_prob + kk * kProbStride);
#pragma unroll
            for (int g4 = 0; g4 < G / 4; ++g4) {
                const float4 p = p_row[g4];
                acc[4 * g4 + 0][0] = fmaf(p.x, v0, acc[4 * g4 + 0][0]);
                acc[4 * g4 + 0][1] = fmaf(p.x, v1, acc[4 * g4 + 0][1]);
                acc[4 * g4 + 1][0] = fmaf(p.y, v0, acc[4 * g4 + 1][0]);
                acc[4 * g4 + 1][1] = fmaf(p.y, v1, acc[4 * g4 + 1][1]);
                acc[4 * g4 + 2][0] = fmaf(p.z, v0, acc[4 * g4 + 2][0]);
                acc[4 * g4 + 2][1] = fmaf(p.z, v1, acc[4 * g4 + 2][1]);
                acc[4 * g4 + 3][0] = fmaf(p.w, v0, acc[4 * g4 + 3][0]);
                acc[4 * g4 + 3][1] = fmaf(p.w, v1, acc[4 * g4 + 3][1]);
            }
        }
        // No trailing barrier: the next tile's writes to s_scores happen before its first
        // barrier only for s_scores (not read in phase C); s_prob / s_rescale are rewritten
        // only after that barrier, by which time every thread has left phase C.
    }

    // ---- Partial results: (m, l) per head by the warp that owns the head, acc by every thread ----
#pragma unroll
    for (int r = 0; r < kHeadsPerWarp; ++r) {
        const int h = warp + kWarpsPerBlock * r;
        if (lane == 0) {
            const size_t slot = (static_cast<size_t>(node) * kQHeads + kv * G + h) * a.num_chunks + chunk;
            a.ws_ml[slot] = make_float2(run_max[r], run_sum[r]);
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const size_t slot = (static_cast<size_t>(node) * kQHeads + kv * G + h) * a.num_chunks + chunk;
        *reinterpret_cast<float2*>(a.ws_acc + slot * kHeadDim + 2 * tid) = make_float2(acc[h][0], acc[h][1]);
    }
}

// Merge: grid = nodes * 16, block = 256, smem = 4 KB weights + 64 B. One block per (node, q head).
// out = sum_c exp(m_c - M) acc_c / sum_c exp(m_c - M) l_c, with chunks of m_c = -inf contributing 0.
__global__ void __launch_bounds__(kThreads)
    flash_merge_kernel(const float2* ws_ml, const float* ws_acc, __half* out, int num_chunks,
                       const int* valid_nodes) {
    __shared__ float s_weight[kMaxMergeChunks];
    __shared__ float s_red[kWarpsPerBlock];
    const int row = static_cast<int>(blockIdx.x);  // node * 16 + q head
    if (valid_nodes != nullptr && row / kQHeads >= *valid_nodes) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = negative_infinity();
    const float2* ml = ws_ml + static_cast<size_t>(row) * num_chunks;

    float m = neg_inf;
    for (int c = tid; c < num_chunks; c += kThreads) {
        m = fmaxf(m, ml[c].x);
    }
    m = warp_max(m);
    if (lane == 0) {
        s_red[warp] = m;
    }
    __syncthreads();
    float max_all = s_red[0];
#pragma unroll
    for (int w = 1; w < kWarpsPerBlock; ++w) {
        max_all = fmaxf(max_all, s_red[w]);
    }
    __syncthreads();  // s_red is reused below

    float denom = 0.0f;
    for (int c = tid; c < num_chunks; c += kThreads) {
        const float2 stats = ml[c];
        const float weight = (stats.x == neg_inf) ? 0.0f : expf(stats.x - max_all);
        s_weight[c] = weight;
        denom += weight * stats.y;
    }
    denom = warp_sum(denom);
    if (lane == 0) {
        s_red[warp] = denom;
    }
    __syncthreads();  // also publishes s_weight
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarpsPerBlock; ++w) {
        total += s_red[w];
    }

    float out0 = 0.0f;
    float out1 = 0.0f;
    const float* acc_row = ws_acc + static_cast<size_t>(row) * num_chunks * kHeadDim;
    for (int c = 0; c < num_chunks; ++c) {
        const float weight = s_weight[c];
        if (weight != 0.0f) {  // block-uniform
            const float2 v = *reinterpret_cast<const float2*>(acc_row + static_cast<size_t>(c) * kHeadDim + 2 * tid);
            out0 = fmaf(weight, v.x, out0);
            out1 = fmaf(weight, v.y, out1);
        }
    }
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;  // fully masked row -> zeros
    __half* dst = out + static_cast<size_t>(row) * kHeadDim + 2 * tid;
    dst[0] = __float2half_rn(out0 * inv);
    dst[1] = __float2half_rn(out1 * inv);
}

// ---------------------------------------------------------------------------
// Host launch helpers.
// ---------------------------------------------------------------------------
void validate_matrix(const W4Matrix& w) {
    if (w.packed == nullptr || w.scales == nullptr || w.zeros == nullptr || w.rows <= 0 || w.cols <= 0 ||
        (w.group != 64 && w.group != 128) || w.padded_cols != w4_padded_cols(w.cols, w.group) ||
        w.group_shift != (w.group == 64 ? 6 : 7)) {
        throw std::invalid_argument("W4Matrix: inconsistent description");
    }
    if ((reinterpret_cast<uintptr_t>(w.packed) & 15u) != 0) {
        throw std::invalid_argument("W4Matrix: packed weights must be 16-byte aligned");
    }
}

template <int B>
void launch_w4_gemm(const W4Matrix& w, const __half* x, __half* y, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>((w.rows + W4Config<B>::kRowsPerBlock - 1) / W4Config<B>::kRowsPerBlock));
    const dim3 block(kThreads);
    QLOTH_LAUNCH(w4_gemm_kernel<B>, grid, block, 0, stream)(w, x, y);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

template <int B>
void launch_w4_rmsnorm_gemm(const W4Matrix& w, const __half* x, const __half* norm_weight, __half* y, float eps,
                            cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>((w.rows + W4Config<B>::kRowsPerBlock - 1) / W4Config<B>::kRowsPerBlock));
    const dim3 block(kThreads);
    QLOTH_LAUNCH(w4_rmsnorm_gemm_kernel<B>, grid, block, 0, stream)(w, x, norm_weight, y, eps);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

template <int G>
void launch_flash_partial(const FlashArgs& args, int num_chunks, int n_kv_heads, int nodes, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(num_chunks), static_cast<unsigned int>(n_kv_heads),
                    static_cast<unsigned int>(nodes));
    const dim3 block(kThreads);
    QLOTH_LAUNCH(flash_partial_kernel<G>, grid, block, 0, stream)(args);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

size_t align_up(size_t value, size_t alignment) { return (value + alignment - 1) / alignment * alignment; }
size_t flash_ml_bytes(int nodes, int num_chunks) {
    return align_up(static_cast<size_t>(nodes) * kQHeads * static_cast<size_t>(num_chunks) * sizeof(float) * 2, 256);
}

// Validates the arguments shared by both stages; returns the key count (0 => nothing to do).
int flash_validate(const TieredKVView& kv, const __half* q, const uint16_t* anc_mask, int nodes, int chunk_keys,
                   void* workspace, size_t workspace_bytes, int* num_chunks_out) {
    if (q == nullptr || anc_mask == nullptr || nodes < 1 || nodes > kMaxTreeNodes ||
        (kv.n_kv_heads != 1 && kv.n_kv_heads != 2) || chunk_keys <= 0 || chunk_keys % 32 != 0 ||
        kv.cold_pages < 0 || kv.cold_pages > kv.cold_stride_pages || kv.hot_tokens < 0 ||
        kv.hot_tokens > kv.hot_stride_tokens || kv.tree_slots < 0 || kv.tree_slots > kMaxTreeNodes) {
        throw std::invalid_argument("ref::flash_decode: invalid arguments");
    }
    if ((kv.cold_pages > 0 && kv.cold == nullptr) || (kv.hot_tokens > 0 && kv.hot == nullptr) ||
        (kv.tree_slots > 0 && kv.tree == nullptr)) {
        throw std::invalid_argument("ref::flash_decode: null KV storage");
    }
    const int n_keys = flash_decode_key_count(kv);
    if (n_keys == 0) {
        return 0;
    }
    *num_chunks_out = flash_decode_num_chunks(n_keys, chunk_keys);
    if (*num_chunks_out > kMaxMergeChunks) {
        throw std::invalid_argument("ref::flash_decode: chunk_keys too small (more than 1024 chunks)");
    }
    if (workspace == nullptr || workspace_bytes < flash_decode_workspace_bytes(nodes, *num_chunks_out)) {
        throw std::invalid_argument("ref::flash_decode: workspace too small");
    }
    return n_keys;
}

}  // namespace

void w4_gemm(const W4Matrix& w, const __half* x, __half* y, int batch, cudaStream_t stream) {
    validate_matrix(w);
    if (x == nullptr || y == nullptr) {
        throw std::invalid_argument("ref::w4_gemm: null activation pointer");
    }
    switch (batch) {
        case 1: launch_w4_gemm<1>(w, x, y, stream); break;
        case 4: launch_w4_gemm<4>(w, x, y, stream); break;
        case 8: launch_w4_gemm<8>(w, x, y, stream); break;
        case 16: launch_w4_gemm<16>(w, x, y, stream); break;
        default: throw std::invalid_argument("ref::w4_gemm: batch must be 1, 4, 8 or 16");
    }
}

void rmsnorm_w4_gemm(const W4Matrix& w, const __half* x, const __half* norm_weight, __half* y, int batch, float eps,
                     cudaStream_t stream) {
    validate_matrix(w);
    if (x == nullptr || norm_weight == nullptr || y == nullptr) {
        throw std::invalid_argument("ref::rmsnorm_w4_gemm: null pointer");
    }
    switch (batch) {
        case 1: launch_w4_rmsnorm_gemm<1>(w, x, norm_weight, y, eps, stream); break;
        case 4: launch_w4_rmsnorm_gemm<4>(w, x, norm_weight, y, eps, stream); break;
        case 8: launch_w4_rmsnorm_gemm<8>(w, x, norm_weight, y, eps, stream); break;
        case 16: launch_w4_rmsnorm_gemm<16>(w, x, norm_weight, y, eps, stream); break;
        default: throw std::invalid_argument("ref::rmsnorm_w4_gemm: batch must be 1, 4, 8 or 16");
    }
}

int flash_decode_choose_chunk_keys(int n_keys, int nodes, int n_kv_heads, int sm_count) {
    const int target_blocks = 4 * std::max(sm_count, 1);
    const int chunks_wanted = std::max(1, target_blocks / std::max(1, nodes * n_kv_heads));
    int chunk = (n_keys + chunks_wanted - 1) / chunks_wanted;
    const int min_for_merge = (n_keys + kMaxMergeChunks - 1) / kMaxMergeChunks;
    chunk = std::max({chunk, min_for_merge, 64});
    return (chunk + 31) / 32 * 32;
}

void flash_decode_partial(const TieredKVView& kv, const __half* q, const uint16_t* anc_mask, int nodes,
                          float attn_scale, int chunk_keys, void* workspace, size_t workspace_bytes,
                          const int* valid_nodes, cudaStream_t stream) {
    int num_chunks = 0;
    const int n_keys = flash_validate(kv, q, anc_mask, nodes, chunk_keys, workspace, workspace_bytes, &num_chunks);
    if (n_keys == 0) {
        return;
    }
    FlashArgs args{};
    args.cold = kv.cold;
    args.hot = kv.hot;
    args.tree = kv.tree;
    args.q = q;
    args.masks = anc_mask;
    args.valid_nodes = valid_nodes;
    args.ws_ml = static_cast<float2*>(workspace);
    args.ws_acc = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + flash_ml_bytes(nodes, num_chunks));
    args.scale = attn_scale;
    args.cold_stride_pages = kv.cold_stride_pages;
    args.n_cold_keys = kv.cold_pages * kPageTokens;
    args.n_public_keys = kv.cold_pages * kPageTokens + kv.hot_tokens;
    args.n_keys = n_keys;
    args.hot_stride_tokens = kv.hot_stride_tokens;
    args.chunk_keys = chunk_keys;
    args.num_chunks = num_chunks;
    if (kv.n_kv_heads == 1) {
        launch_flash_partial<16>(args, num_chunks, kv.n_kv_heads, nodes, stream);
    } else {
        launch_flash_partial<8>(args, num_chunks, kv.n_kv_heads, nodes, stream);
    }
}

void flash_decode_merge(int nodes, int num_chunks, void* workspace, __half* out, const int* valid_nodes,
                        cudaStream_t stream) {
    if (nodes < 1 || num_chunks < 1 || num_chunks > kMaxMergeChunks || workspace == nullptr || out == nullptr) {
        throw std::invalid_argument("ref::flash_decode_merge: invalid arguments");
    }
    const float2* ws_ml = static_cast<const float2*>(workspace);
    const float* ws_acc =
        reinterpret_cast<const float*>(static_cast<unsigned char*>(workspace) + flash_ml_bytes(nodes, num_chunks));
    const dim3 merge_grid(static_cast<unsigned int>(nodes * kQHeads));
    const dim3 block(kThreads);
    QLOTH_LAUNCH(flash_merge_kernel, merge_grid, block, 0, stream)(ws_ml, ws_acc, out, num_chunks, valid_nodes);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

void flash_decode(const TieredKVView& kv, const __half* q, const uint16_t* anc_mask, int nodes, float attn_scale,
                  int chunk_keys, void* workspace, size_t workspace_bytes, __half* out, const int* valid_nodes,
                  cudaStream_t stream) {
    if (out == nullptr) {
        throw std::invalid_argument("ref::flash_decode: null output");
    }
    int num_chunks = 0;
    const int n_keys = flash_validate(kv, q, anc_mask, nodes, chunk_keys, workspace, workspace_bytes, &num_chunks);
    if (n_keys == 0) {
        QLOTH_CUDA_CHECK(
            cudaMemsetAsync(out, 0, static_cast<size_t>(nodes) * kQHeads * kHeadDim * sizeof(__half), stream));
        return;
    }
    ref::flash_decode_partial(kv, q, anc_mask, nodes, attn_scale, chunk_keys, workspace, workspace_bytes, valid_nodes, stream);
    ref::flash_decode_merge(nodes, num_chunks, workspace, out, valid_nodes, stream);
}

}  // namespace qloth::v2::cuda::ref
