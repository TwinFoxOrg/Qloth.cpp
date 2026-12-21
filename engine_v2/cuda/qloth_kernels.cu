// Qloth-Engine v2 CUDA kernels (Phase 2: optimised). See qloth_kernels.cuh for the data-layout contracts.
//
// Every kernel below is written for sm_80+ (FP32 CUDA cores, no tensor cores) and uses static shared
// memory below 48 KB, so no cudaFuncSetAttribute opt-in is needed. The verified first-generation scalar
// kernels live on as correctness oracles in qloth_kernels_ref.cu (namespace qloth::v2::cuda::ref).

#include "qloth_kernels.cuh"

#include <algorithm>
#include <cstdint>

namespace qloth::v2::cuda {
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
// Exact nibble -> FP32 conversion without I2F / F2F.
//
// (0x4B000000 | q) is the FP32 number 2^23 + q (q in [0, 15] sits in the mantissa LSBs), and
// subtracting 2^23 is exact, so the result is exactly (float) q. This is the FP32 twin of the FP16
// trick (0x6400 | q) - 1024.0h: 1 LOP3 + 1 FADD per nibble, no int->float conversion instruction
// (quarter rate on sm_80) and no half2 arithmetic, so the CPU emulator validates the identical code.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float nibble_to_float(unsigned int word, int shift) {
    return __int_as_float(static_cast<int>(0x4B000000u | ((word >> shift) & 15u))) - 8388608.0f;
}

// ---------------------------------------------------------------------------
// W4A16 GEMV (B = 1): streaming warp-per-row kernel, no shared memory, no barriers.
//
// Block: 2 warps (64 threads). A warp owns RPW consecutive output rows (RPW = 1/2/4 picked from `rows`
// so that even the 704-row MoE matrices fill > 108 SMs: 4 / 8 / 16 rows per CTA). One warp step covers
// 1024 columns: lane l loads one 128-bit word (32 nibbles = columns step*1024 + 32 l .. +31) of each of
// its rows, plus the 32 FP16 activations of that chunk straight from L1 (4 x 128-bit, reused for all RPW
// rows). Group factorisation (scale/zero are constant over the chunk):
//     acc += scale * sum_c(q_c * a_c) + zero * sum_c(a_c)
// with sum_c(a_c) computed once per chunk and shared by the RPW rows; the 32-term dot product uses 4
// independent FP32 chains. The next step's loads are issued before the current step is consumed
// (ping-pong register tiles A/B). The row sum is completed with a full-warp shuffle reduction.
// Registers/thread are dominated by 2 x (RPW*4 weight words + 16 activation words) (~110 at RPW = 4).
// Tail columns: chunks starting at or beyond `cols` are skipped; a partial chunk (cols % 32 != 0) has a
// zero-filled activation tail, so its q = 0 nibbles contribute nothing to either term.
// ---------------------------------------------------------------------------
constexpr int kGemvWarps = 2;
constexpr int kGemvThreads = kGemvWarps * 32;
constexpr int kGemvStepCols = 1024;

template <int RPW>
struct GemvTile {
    uint4 w[RPW];  // packed weights of the lane's chunk, one word per row
    float scale[RPW];
    float zero[RPW];
    uint4 x[4];  // FP16 activations of the chunk (8 per uint4)
    bool valid;  // false: chunk beyond `cols` (or step beyond the row)
};

__device__ __forceinline__ uint4 load_x8(const __half* x, int start, int limit, bool vec_ok) {
    if (vec_ok) {
        return start < limit ? *reinterpret_cast<const uint4*>(x + start) : make_uint4(0u, 0u, 0u, 0u);
    }
    unsigned int b[8];
    load_halves8(x, start, limit, false, b);
    return make_uint4(b[0] | (b[1] << 16), b[2] | (b[3] << 16), b[4] | (b[5] << 16), b[6] | (b[7] << 16));
}

template <int RPW>
__device__ __forceinline__ void gemv_load(GemvTile<RPW>& t, int step, int steps, int lane, const W4Matrix& w,
                                          const int (&row)[RPW], const __half* x, bool x_vec) {
    const int col0 = step * kGemvStepCols + lane * 32;
    t.valid = step < steps && col0 < w.cols;
    if (!t.valid) {
        return;
    }
    const int groups = w.padded_cols >> w.group_shift;
    const int group = col0 >> w.group_shift;
    const size_t row_bytes = static_cast<size_t>(w.padded_cols) >> 1;  // multiple of 32 B
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        // col0 is a multiple of 32 below `cols` <= padded_cols (a multiple of 64): the 16 B are in bounds.
        t.w[r] = __ldcs(reinterpret_cast<const uint4*>(w.packed + static_cast<size_t>(row[r]) * row_bytes + (col0 >> 1)));
        const size_t meta = static_cast<size_t>(row[r]) * groups + group;
        t.scale[r] = __half2float(w.scales[meta]);
        t.zero[r] = __half2float(w.zeros[meta]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        t.x[j] = load_x8(x, col0 + 8 * j, w.cols, x_vec);
    }
}

template <int RPW>
__device__ __forceinline__ void gemv_compute(const GemvTile<RPW>& t, float (&acc)[RPW]) {
    float a[32];
    const unsigned int xw[16] = {t.x[0].x, t.x[0].y, t.x[0].z, t.x[0].w, t.x[1].x, t.x[1].y, t.x[1].z, t.x[1].w,
                                 t.x[2].x, t.x[2].y, t.x[2].z, t.x[2].w, t.x[3].x, t.x[3].y, t.x[3].z, t.x[3].w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        a[2 * i] = half_bits_to_float(xw[i]);
        a[2 * i + 1] = half_bits_to_float(xw[i] >> 16);
    }
    float sa_part[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        sa_part[k] = ((a[8 * k] + a[8 * k + 1]) + (a[8 * k + 2] + a[8 * k + 3])) +
                     ((a[8 * k + 4] + a[8 * k + 5]) + (a[8 * k + 6] + a[8 * k + 7]));
    }
    const float sa = (sa_part[0] + sa_part[1]) + (sa_part[2] + sa_part[3]);
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const unsigned int wd[4] = {t.w[r].x, t.w[r].y, t.w[r].z, t.w[r].w};
        float d[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {  // 4 independent accumulation chains
            float s = 0.0f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                s = fmaf(nibble_to_float(wd[k], 4 * n), a[8 * k + n], s);
            }
            d[k] = s;
        }
        const float dot = (d[0] + d[1]) + (d[2] + d[3]);
        acc[r] = fmaf(t.scale[r], dot, fmaf(t.zero[r], sa, acc[r]));
    }
}

// grid = ceil(rows / (2 * RPW)), block = 64, no shared memory.
template <int RPW>
__global__ void __launch_bounds__(kGemvThreads) w4_gemv_kernel(W4Matrix w, const __half* x, __half* y) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_base = (static_cast<int>(blockIdx.x) * kGemvWarps + warp) * RPW;
    int row[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        row[r] = imin(row_base + r, w.rows - 1);  // rows past the end re-read the last row, never stored
    }
    const bool x_vec = ((w.cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
    const int steps = (w.cols + kGemvStepCols - 1) / kGemvStepCols;

    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
    }
    GemvTile<RPW> tile_a;
    GemvTile<RPW> tile_b;
    gemv_load<RPW>(tile_a, 0, steps, lane, w, row, x, x_vec);
    for (int step = 0; step < steps; step += 2) {
        gemv_load<RPW>(tile_b, step + 1, steps, lane, w, row, x, x_vec);  // prefetch while A is consumed
        if (tile_a.valid) {
            gemv_compute<RPW>(tile_a, acc);
        }
        gemv_load<RPW>(tile_a, step + 2, steps, lane, w, row, x, x_vec);  // prefetch while B is consumed
        if (tile_b.valid) {
            gemv_compute<RPW>(tile_b, acc);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float sum = warp_sum(acc[r]);  // all 32 lanes participate
        if (lane == 0 && row_base + r < w.rows) {
            y[row_base + r] = __float2half_rn(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// W4A16 GEMM (B = 1, 4, 8, 16 activation rows share each dequantised weight), CUDA-core path.
//
// Block: 4 warps (128 threads), RPW in {1, 2} output rows per warp (4 / 8 rows per CTA, so even 704-row
// matrices fill > 108 SMs). Accumulators: RPW * B <= 32 FP32 per lane (the old 4-row x 16-batch tile held 64
// and spilled). Columns are processed in tiles of 512: lane l owns the 16 columns tile + 16 l .. +15 (one
// 64-bit weight word per row). Per tile the block stages the B x 512 activations as FP32 in shared memory
// ([lane chunk][column][batch], zero beyond `cols`), then every lane walks its 16 columns: the B
// activations come from shared memory as 128-bit loads (lanes read distinct 16-byte slots because the chunk
// stride is 16 B + 4 words, so each quarter-warp is conflict free), and each dequantised weight
// (fmaf(q, scale, zero), exactly the reference rounding) is applied to all B of them. Row sums are
// completed with a full-warp shuffle reduction at the end.
// Shared memory: 32 * (16 B + 4) * 4 bytes = 33.3 KB (B = 16), 16.9 KB (8), 8.7 KB (4), 2.6 KB (1).
// The weight/meta loads of a tile are issued before the staging of its activations (overlap).
// ---------------------------------------------------------------------------
constexpr int kGemmWarps = 4;
constexpr int kGemmThreads = kGemmWarps * 32;
constexpr int kGemmLaneCols = 16;
constexpr int kGemmTileCols = kGemmLaneCols * 32;

__host__ __device__ constexpr int gemm_cfg(int batch, int rows_per_warp, int warps = kGemmWarps) {
    return batch | (rows_per_warp << 8) | (warps << 16);
}
__host__ __device__ constexpr int gemm_act_stride(int batch) { return kGemmLaneCols * batch + 4; }  // floats per lane chunk
__host__ __device__ constexpr int gemm_act_floats(int batch) { return 32 * gemm_act_stride(batch); }

template <int B, bool kFuseNorm, int kWarps>
__device__ __forceinline__ void gemm_stage_tile(const __half* x, const __half* norm_weight, const float* inv_rms,
                                                float* act, int tile, int cols, int tid) {
    constexpr int kStride = gemm_act_stride(B);
    constexpr int kBlockThreads = kWarps * 32;
    const bool x_vec = ((cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
    [[maybe_unused]] bool w_vec = false;
    if constexpr (kFuseNorm) {
        w_vec = ((cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(norm_weight) & 15u) == 0);
    }
    for (int item = tid; item < 32 * B; item += kBlockThreads) {
        const int l = item / B;  // chunk of the tile; batch varies fastest => conflict-light stores
        const int b = item - l * B;
        const int col = tile + kGemmLaneCols * l;
        const __half* x_row = x + static_cast<size_t>(b) * cols;
        float* dst = act + l * kStride + b;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned int xb[8];
            load_halves8(x_row, col + 8 * h, cols, x_vec, xb);
            if constexpr (kFuseNorm) {
                unsigned int wb[8];
                load_halves8(norm_weight, col + 8 * h, cols, w_vec, wb);
                const float inv = inv_rms[b];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    xb[e] = (col + 8 * h + e < cols)
                                ? rmsnorm_to_half_bits(half_bits_to_float(xb[e]), inv, half_bits_to_float(wb[e]))
                                : 0u;
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                dst[(8 * h + e) * B] = half_bits_to_float(xb[e]);
            }
        }
    }
}

template <int B, int RPW>
__device__ __forceinline__ void gemm_compute(const uint2 (&wv)[RPW], const float (&scale)[RPW],
                                             const float (&zero)[RPW], const float* act_lane,
                                             float (&acc)[RPW][B]) {
#pragma unroll
    for (int j = 0; j < kGemmLaneCols; ++j) {
        float a[B];
        if constexpr (B >= 4) {
#pragma unroll
            for (int g = 0; g < B / 4; ++g) {
                const float4 v = *reinterpret_cast<const float4*>(act_lane + j * B + 4 * g);
                a[4 * g + 0] = v.x;
                a[4 * g + 1] = v.y;
                a[4 * g + 2] = v.z;
                a[4 * g + 3] = v.w;
            }
        } else {
            a[0] = act_lane[j];
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const unsigned int word = j < 8 ? wv[r].x : wv[r].y;
            const float weight = fmaf(nibble_to_float(word, 4 * (j & 7)), scale[r], zero[r]);
#pragma unroll
            for (int b = 0; b < B; ++b) {
                acc[r][b] = fmaf(weight, a[b], acc[r][b]);
            }
        }
    }
}

template <int kCfg, bool kFuseNorm>
__device__ __forceinline__ void w4_gemm_body(const W4Matrix& w, const __half* x, const __half* norm_weight,
                                             __half* y, float eps, float* act, float* inv_rms) {
    constexpr int B = kCfg & 0xff;
    constexpr int RPW = (kCfg >> 8) & 0xff;
    constexpr int kWarps = kCfg >> 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (kFuseNorm) {
        // Statistics once per block (not per output row); normalisation is applied while staging.
        for (int b = warp; b < B; b += kWarps) {
            const float inv = warp_inv_rms(x + static_cast<size_t>(b) * w.cols, w.cols, lane, eps);
            if (lane == 0) {
                inv_rms[b] = inv;
            }
        }
        __syncthreads();
    }

    const int row_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * RPW;
    const int groups = w.padded_cols >> w.group_shift;
    const size_t row_bytes = static_cast<size_t>(w.padded_cols) >> 1;  // multiple of 32 B
    int row[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        row[r] = imin(row_base + r, w.rows - 1);  // rows past the end re-read the last row, never stored
    }

    float acc[RPW][B];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            acc[r][b] = 0.0f;
        }
    }

    const float* act_lane = act + lane * gemm_act_stride(B);
    for (int tile = 0; tile < w.cols; tile += kGemmTileCols) {
        const int col0 = tile + kGemmLaneCols * lane;
        const bool valid = col0 < w.cols;  // lane chunk inside the logical columns
        uint2 wv[RPW];
        float scale[RPW];
        float zero[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            wv[r] = make_uint2(0u, 0u);
            scale[r] = 0.0f;
            zero[r] = 0.0f;
        }
        if (valid) {
            const int group = col0 >> w.group_shift;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                // col0 is a multiple of 16 below cols <= padded_cols (multiple of 64): the 8 B are in bounds.
                wv[r] = __ldcs(reinterpret_cast<const uint2*>(w.packed + static_cast<size_t>(row[r]) * row_bytes + (col0 >> 1)));
                const size_t meta = static_cast<size_t>(row[r]) * groups + group;
                scale[r] = __half2float(w.scales[meta]);
                zero[r] = __half2float(w.zeros[meta]);
            }
        }
        gemm_stage_tile<B, kFuseNorm, kWarps>(x, norm_weight, inv_rms, act, tile, w.cols, tid);
        __syncthreads();
        if (valid) {
            gemm_compute<B, RPW>(wv, scale, zero, act_lane, acc);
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

// grid = ceil(rows / (kWarps * RPW)), block = kWarps * 32, static smem = gemm_act_floats(B) * 4 bytes (<= 33280).
template <int kCfg>
__global__ void __launch_bounds__((kCfg >> 16) * 32) w4_gemm_kernel(W4Matrix w, const __half* x, __half* y) {
    __shared__ __align__(16) float act[gemm_act_floats(kCfg & 0xff)];
    w4_gemm_body<kCfg, false>(w, x, nullptr, y, 0.0f, act, nullptr);
}

// Same grid/block; smem additionally holds B per-row inverse RMS values.
template <int kCfg>
__global__ void __launch_bounds__((kCfg >> 16) * 32)
    w4_rmsnorm_gemm_kernel(W4Matrix w, const __half* x, const __half* norm_weight, __half* y, float eps) {
    __shared__ __align__(16) float act[gemm_act_floats(kCfg & 0xff)];
    __shared__ float inv_rms[kCfg & 0xff];
    w4_gemm_body<kCfg, true>(w, x, norm_weight, y, eps, act, inv_rms);
}

// ---------------------------------------------------------------------------
// RMSNorm (separate) -- grid = ceil(rows / 8), block = 256, no shared memory.
// One warp normalises one row of n halves; x/y/weight [rows][n].
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
    rmsnorm_kernel(const __half* x, const __half* weight, __half* y, int rows, int n, float eps,
                   const int* valid_rows) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    const int live_rows = valid_rows != nullptr ? imin(rows, imax(*valid_rows, 0)) : rows;
    if (row >= live_rows) {
        return;  // whole warp leaves together; no block-level barrier in this kernel
    }
    const __half* x_row = x + static_cast<size_t>(row) * n;
    __half* y_row = y + static_cast<size_t>(row) * n;
    const float inv_rms = warp_inv_rms(x_row, n, lane, eps);

    const bool vec = ((n & 7) == 0) &&
                     (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weight) |
                        reinterpret_cast<uintptr_t>(y)) & 15u) == 0);
    if (vec) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        uint4* y4 = reinterpret_cast<uint4*>(y_row);
        for (int i = lane; i < (n >> 3); i += 32) {
            const uint4 xv = x4[i];
            const uint4 wv = w4[i];
            const unsigned int xw[4] = {xv.x, xv.y, xv.z, xv.w};
            const unsigned int ww[4] = {wv.x, wv.y, wv.z, wv.w};
            unsigned int out[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned int lo = rmsnorm_to_half_bits(half_bits_to_float(xw[k]), inv_rms, half_bits_to_float(ww[k]));
                const unsigned int hi = rmsnorm_to_half_bits(half_bits_to_float(xw[k] >> 16), inv_rms, half_bits_to_float(ww[k] >> 16));
                out[k] = lo | (hi << 16);
            }
            y4[i] = make_uint4(out[0], out[1], out[2], out[3]);
        }
    } else {
        for (int i = lane; i < n; i += 32) {
            const unsigned int bits = rmsnorm_to_half_bits(__half2float(x_row[i]), inv_rms, __half2float(weight[i]));
            y_row[i] = __ushort_as_half(static_cast<unsigned short>(bits));
        }
    }
}

// ---------------------------------------------------------------------------
// GeGLU: out = gelu_tanh(gate) * up -- grid-stride, block = 256, no shared memory.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float gelu_tanh(float x) {
    const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void __launch_bounds__(kThreads)
    geglu_kernel(const __half* gate, const __half* up, __half* out, int rows, int n, const int* valid_rows) {
    const int live_rows = valid_rows != nullptr ? imin(rows, imax(*valid_rows, 0)) : rows;
    const size_t total = static_cast<size_t>(live_rows) * static_cast<size_t>(n);
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec = ((n & 7) == 0) &&
                     (((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
                        reinterpret_cast<uintptr_t>(out)) & 15u) == 0);
    if (vec) {
        const uint4* g4 = reinterpret_cast<const uint4*>(gate);
        const uint4* u4 = reinterpret_cast<const uint4*>(up);
        uint4* o4 = reinterpret_cast<uint4*>(out);
        for (size_t i = first; i < total / 8; i += stride) {
            const uint4 gv = g4[i];
            const uint4 uv = u4[i];
            const unsigned int gw[4] = {gv.x, gv.y, gv.z, gv.w};
            const unsigned int uw[4] = {uv.x, uv.y, uv.z, uv.w};
            unsigned int ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned int lo = float_to_half_bits(gelu_tanh(half_bits_to_float(gw[k])) * half_bits_to_float(uw[k]));
                const unsigned int hi = float_to_half_bits(gelu_tanh(half_bits_to_float(gw[k] >> 16)) * half_bits_to_float(uw[k] >> 16));
                ow[k] = lo | (hi << 16);
            }
            o4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (size_t i = first; i < total; i += stride) {
            out[i] = __float2half_rn(gelu_tanh(__half2float(gate[i])) * __half2float(up[i]));
        }
    }
}

// ---------------------------------------------------------------------------
// Softcap and multi-block argmax over a long logits row (262,144 floats).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float softcap_value(float x) { return kSoftcap * tanhf(x * (1.0f / kSoftcap)); }

// grid = min(ceil(n / 1024), 1024), block = 256; float4 main loop + scalar tail.
__global__ void __launch_bounds__(kThreads) softcap_kernel(const float* in, float* out, int n) {
    const int first = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const int n4 = n >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (int i = first; i < n4; i += stride) {
        const float4 v = in4[i];
        out4[i] = make_float4(softcap_value(v.x), softcap_value(v.y), softcap_value(v.z), softcap_value(v.w));
    }
    for (int i = n4 * 4 + first; i < n; i += stride) {
        out[i] = softcap_value(in[i]);
    }
}

constexpr int kArgmaxBlocks = 256;
constexpr int kIndexNone = 0x7fffffff;

// (value, index) ordering: larger value wins, equal values -> lower index.
__device__ __forceinline__ bool argmax_better(float v, int i, float best, int best_i) {
    return v > best || (v == best && i < best_i);
}

// Block-wide reduction; the result is valid in thread 0. Every thread must call it.
__device__ __forceinline__ void argmax_block_reduce(float& best, int& best_i, float* s_val, int* s_idx) {
    for (int delta = 16; delta > 0; delta >>= 1) {
        const float other = __shfl_xor_sync(kFullMask, best, delta);
        const int other_i = __shfl_xor_sync(kFullMask, best_i, delta);
        if (argmax_better(other, other_i, best, best_i)) {
            best = other;
            best_i = other_i;
        }
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_val[warp] = best;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        best = lane < kWarpsPerBlock ? s_val[lane] : negative_infinity();
        best_i = lane < kWarpsPerBlock ? s_idx[lane] : kIndexNone;
        for (int delta = 16; delta > 0; delta >>= 1) {
            const float other = __shfl_xor_sync(kFullMask, best, delta);
            const int other_i = __shfl_xor_sync(kFullMask, best_i, delta);
            if (argmax_better(other, other_i, best, best_i)) {
                best = other;
                best_i = other_i;
            }
        }
    }
}

// Stage 1: grid = kArgmaxBlocks, block = 256. Each thread scans increasing indices.
__global__ void __launch_bounds__(kThreads)
    argmax_partial_kernel(const float* logits, int n, float* part_val, int* part_idx) {
    __shared__ float s_val[kWarpsPerBlock];
    __shared__ int s_idx[kWarpsPerBlock];
    const int first = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const int n4 = n >> 2;
    const float4* logits4 = reinterpret_cast<const float4*>(logits);
    float best = negative_infinity();
    int best_i = kIndexNone;
    for (int i = first; i < n4; i += stride) {
        const float4 v = logits4[i];
        const int base = i * 4;
        if (argmax_better(v.x, base, best, best_i)) { best = v.x; best_i = base; }
        if (argmax_better(v.y, base + 1, best, best_i)) { best = v.y; best_i = base + 1; }
        if (argmax_better(v.z, base + 2, best, best_i)) { best = v.z; best_i = base + 2; }
        if (argmax_better(v.w, base + 3, best, best_i)) { best = v.w; best_i = base + 3; }
    }
    for (int i = n4 * 4 + first; i < n; i += stride) {
        const float v = logits[i];
        if (argmax_better(v, i, best, best_i)) { best = v; best_i = i; }
    }
    argmax_block_reduce(best, best_i, s_val, s_idx);
    if (threadIdx.x == 0) {
        part_val[blockIdx.x] = best;
        part_idx[blockIdx.x] = best_i;
    }
}

// Stage 2: one block reduces the kArgmaxBlocks partial results.
__global__ void __launch_bounds__(kThreads)
    argmax_final_kernel(const float* part_val, const int* part_idx, int count, int* out) {
    __shared__ float s_val[kWarpsPerBlock];
    __shared__ int s_idx[kWarpsPerBlock];
    float best = negative_infinity();
    int best_i = kIndexNone;
    for (int i = static_cast<int>(threadIdx.x); i < count; i += kThreads) {
        if (argmax_better(part_val[i], part_idx[i], best, best_i)) {
            best = part_val[i];
            best_i = part_idx[i];
        }
    }
    argmax_block_reduce(best, best_i, s_val, s_idx);
    if (threadIdx.x == 0) {
        *out = best_i == kIndexNone ? 0 : best_i;
    }
}

// ---------------------------------------------------------------------------
// Tiered k_eq_v flash decode, split-K, all tree nodes batched in one CTA.
//
// Kernel 1 (flash_partial_kernel<G>): grid = (num_chunks, n_kv_heads), block = 256.
// A CTA owns ALL G = 16 / n_kv_heads q heads of its kv head and one contiguous chunk of keys, and walks
// every live tree node over that chunk (node loop outermost): the chunk's KV (<= ~90 KB packed) stays in
// L2 after the first node's pass, so the shared public prefix is fetched from DRAM once for all nodes;
// only the per-node tree mask (trailing slots) and the query differ between passes.
// Keys are processed in tiles of 32:
//   S. cold tiles (always 32 whole keys, page aligned): the packed tile (32 x 320 nibble bytes + 32 x 5 FP16
//      scales and zeros, all contiguous 16-byte aligned) is staged into shared memory ONCE per tile with
//      128-bit loads (prefetched one tile ahead into registers) and used by both the K phase and the V phase;
//      scales/zeros are converted to FP32 while staging. Hot / tree keys are read straight from global.
//   A. warp w scores keys 4w..4w+3 for all G heads; lane l owns query/key dims {128 j + 4 l + e}; K is rebuilt
//      from [V | K_R] with the two rotated spans ([0,64) <- K_R[0:64], [256,320) <- K_R[64:128]).
//      4 key partials are reduced across the warp with 6 shuffles.
//   B. warp w updates the online softmax (m, l) of heads w, w+8; lane = key in the tile.
//   C. thread t accumulates dims (2t, 2t+1) of V for all G heads: acc[G][2] in registers.
// The CTA writes (m, l, acc[512]) per head and chunk to the split-K workspace (layout unchanged:
// [node][q head][chunk]). Kernel 2 (flash_merge_kernel) merges the chunks with log-sum-exp.
//
// Shared memory (G = 16): q 32 KB + scores 2 KB + probabilities 2.5 KB + rescale 64 B + packed tile 10 KB
// + scale/zero 1.25 KB = 48,960 B (192 B under the 48 KB static limit; checked by static_assert).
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

// Staged cold tile = 32 contiguous tokens of one page: 640 x 16 B nibble rows, then 20 x 16 B of scales and
// 20 x 16 B of zeros (token0 is a multiple of 32, so every source address is 16-byte aligned).
constexpr int kTileRowItems = kFlashTileKeys * kColdTokenBytes / 16;         // 640
constexpr int kTileMetaItems = kFlashTileKeys * kKVGroupsPerToken * 2 / 16;  // 20 (scales) / 20 (zeros)
constexpr int kTileItems = kTileRowItems + 2 * kTileMetaItems;               // 680
constexpr int kTilePrefetch = (kTileItems + kThreads - 1) / kThreads;        // 3 uint4 per thread
static_assert(kFlashTileKeys * kKVGroupsPerToken * 2 % 16 == 0, "scale/zero tile rows must be 16-byte multiples");

template <int G>
struct FlashSmem {
    __half q[G * kHeadDim];  // FP16 saves 16 KB for G=16 -> 32.6 KB total (2-3 CTAs/SM on A100)
    float scores[G * kFlashTileKeys];
    float prob[kFlashTileKeys * (G + 4)];  // +4 keeps float4 alignment and spreads banks
    float rescale[G];
    unsigned char kv[kFlashTileKeys * kColdTokenBytes];
    float scale[kFlashTileKeys * kKVGroupsPerToken];
    float zero[kFlashTileKeys * kKVGroupsPerToken];
};
static_assert(sizeof(FlashSmem<16>) <= 36 * 1024, "flash shared memory must fit <= 36 KB for multi-CTA occupancy");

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
    int nodes;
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

// ---- cold tile staging ------------------------------------------------------------------------------
__device__ __forceinline__ const uint4* flash_tile_src(const FlashArgs& a, int kv, int k0, int item) {
    const int page = k0 >> 8;  // k0 is a multiple of 32, so a tile never straddles a page
    const int token0 = k0 & (kPageTokens - 1);
    const unsigned char* page_ptr = a.cold + (static_cast<size_t>(kv) * a.cold_stride_pages + page) * kKVPageBytes;
    if (item < kTileRowItems) {
        return reinterpret_cast<const uint4*>(page_ptr + token0 * kColdTokenBytes + 16 * item);
    }
    if (item < kTileRowItems + kTileMetaItems) {
        return reinterpret_cast<const uint4*>(page_ptr + kColdNibbleBytes + token0 * (2 * kKVGroupsPerToken) +
                                              16 * (item - kTileRowItems));
    }
    return reinterpret_cast<const uint4*>(page_ptr + kColdNibbleBytes + kColdMetaBytes +
                                          token0 * (2 * kKVGroupsPerToken) +
                                          16 * (item - kTileRowItems - kTileMetaItems));
}

__device__ __forceinline__ void flash_tile_load(const FlashArgs& a, int kv, int k0, int tid,
                                                uint4 (&pre)[kTilePrefetch]) {
#pragma unroll
    for (int i = 0; i < kTilePrefetch; ++i) {
        const int item = tid + i * kThreads;
        if (item < kTileItems) {
            pre[i] = *flash_tile_src(a, kv, k0, item);
        }
    }
}

template <int G>
__device__ __forceinline__ void flash_tile_store(FlashSmem<G>& sm, int tid, const uint4 (&pre)[kTilePrefetch]) {
#pragma unroll
    for (int i = 0; i < kTilePrefetch; ++i) {
        const int item = tid + i * kThreads;
        if (item < kTileRowItems) {
            *reinterpret_cast<uint4*>(sm.kv + 16 * item) = pre[i];
        } else if (item < kTileItems) {
            const bool is_zero = item >= kTileRowItems + kTileMetaItems;
            float* dst = (is_zero ? sm.zero : sm.scale) + 8 * (item - kTileRowItems - (is_zero ? kTileMetaItems : 0));
            const unsigned int words[4] = {pre[i].x, pre[i].y, pre[i].z, pre[i].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst[2 * k] = half_bits_to_float(words[k]);
                dst[2 * k + 1] = half_bits_to_float(words[k] >> 16);
            }
        }
    }
}

// ---- phase A: the 16 K coordinates {128 j + 4 lane + e} of one key for this lane ----------------------
template <int G>
__device__ __forceinline__ void flash_load_k_cold(const FlashSmem<G>& sm, int key_in_tile, int lane,
                                                  float (&k_out)[kFlashLaneDims]) {
    const unsigned char* row = sm.kv + key_in_tile * kColdTokenBytes;
    const float* scales = sm.scale + key_in_tile * kKVGroupsPerToken;
    const float* zeros = sm.zero + key_in_tile * kKVGroupsPerToken;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const bool from_kr = lane < kRotLanes && (j == kRotSegment0 || j == kRotSegment1);
        const int group = from_kr ? kKVGroupsPerToken - 1 : j;  // last group = the K_R values
        // K_R[0:64] starts at value index 512, K_R[64:128] at 512 + 64; two values per byte.
        const int byte_offset = from_kr ? ((kHeadDim + (j == kRotSegment1 ? kRotSpan : 0)) / 2 + 2 * lane)
                                        : (kKVGroup / 2 * j + 2 * lane);
        const unsigned int two_bytes = *reinterpret_cast<const unsigned short*>(row + byte_offset);
        const float scale = scales[group];
        const float zero = zeros[group];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            k_out[4 * j + e] = fmaf(nibble_to_float(two_bytes, 4 * e), scale, zero);
        }
    }
}

__device__ __forceinline__ void flash_load_k_fp16(const FlashArgs& a, int kv, int key, int lane,
                                                  float (&k_out)[kFlashLaneDims]) {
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

// ---- phase C: V coordinates (2 tid, 2 tid + 1) of one key ----------------------------------------------
template <int G>
__device__ __forceinline__ void flash_load_v_cold(const FlashSmem<G>& sm, int key_in_tile, int tid, float& v0,
                                                  float& v1) {
    const unsigned int packed = sm.kv[key_in_tile * kColdTokenBytes + tid];
    const int group = tid >> 6;  // dims 2 tid, 2 tid + 1 share group (2 tid) / 128
    const float scale = sm.scale[key_in_tile * kKVGroupsPerToken + group];
    const float zero = sm.zero[key_in_tile * kKVGroupsPerToken + group];
    v0 = fmaf(nibble_to_float(packed, 0), scale, zero);
    v1 = fmaf(nibble_to_float(packed, 4), scale, zero);
}

__device__ __forceinline__ void flash_load_v_fp16(const FlashArgs& a, int kv, int key, int tid, float& v0,
                                                  float& v1) {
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

// One node over one key chunk. Every thread of the CTA executes every barrier (all branches that skip work
// are CTA-uniform: they depend only on the chunk, the tile and the node's mask).
template <int G>
__device__ __forceinline__ void flash_node_pass(const FlashArgs& a, FlashSmem<G>& sm, int node, int kv, int chunk,
                                                int k_begin, int k_end) {
    constexpr int kHeadsPerWarp = G / kWarpsPerBlock;  // 1 or 2
    constexpr int kProbStride = G + 4;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = negative_infinity();

    const __half* q_group = a.q + (static_cast<size_t>(node) * kQHeads + static_cast<size_t>(kv) * G) * kHeadDim;
    for (int i = tid; i < G * kHeadDim; i += kThreads) {
        sm.q[i] = q_group[i];
    }

    const unsigned int tree_mask = a.masks[node];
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
    uint4 pre[kTilePrefetch];
#pragma unroll
    for (int i = 0; i < kTilePrefetch; ++i) {
        pre[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (k_begin < a.n_cold_keys) {
        flash_tile_load(a, kv, k_begin, tid, pre);
    }

    for (int k0 = k_begin; k0 < k_end; k0 += kFlashTileKeys) {
        const unsigned int bits = flash_tile_bits(k0, k_end, a.n_public_keys, tree_mask);
        if (bits == 0u) {
            continue;  // uniform: no visible key in this tile (pure tree region)
        }
        const bool cold_tile = k0 < a.n_cold_keys;  // whole tile cold (cold keys are a multiple of 256)

        __syncthreads();  // (T0) every thread is done with the previous tile's shared data; also publishes sm.q
        if (cold_tile) {
            flash_tile_store<G>(sm, tid, pre);
        }
        __syncthreads();  // (T1) tile staged
        if (cold_tile && k0 + kFlashTileKeys < k_end && k0 + kFlashTileKeys < a.n_cold_keys) {
            flash_tile_load(a, kv, k0 + kFlashTileKeys, tid, pre);  // next tile: overlaps phases A-C
        }

        // ---- Phase A: scores S[h][key] for the 4 keys owned by this warp ----
        const int key_base = warp * kFlashKeysPerWarp;
        const unsigned int warp_bits = (bits >> key_base) & 0xfu;
        if (warp_bits == 0u) {
            for (int idx = lane; idx < kFlashKeysPerWarp * G; idx += 32) {
                sm.scores[(idx / kFlashKeysPerWarp) * kFlashTileKeys + key_base + (idx % kFlashKeysPerWarp)] = neg_inf;
            }
        } else {
            float k_regs[kFlashKeysPerWarp][kFlashLaneDims];
#pragma unroll
            for (int r = 0; r < kFlashKeysPerWarp; ++r) {
                if ((warp_bits >> r) & 1u) {
                    if (cold_tile) {
                        flash_load_k_cold<G>(sm, key_base + r, lane, k_regs[r]);
                    } else {
                        flash_load_k_fp16(a, kv, k0 + key_base + r, lane, k_regs[r]);
                    }
                } else {
#pragma unroll
                    for (int d = 0; d < kFlashLaneDims; ++d) {
                        k_regs[r][d] = 0.0f;
                    }
                }
            }
#pragma unroll 2
            for (int h = 0; h < G; ++h) {
                const uint2* q_row = reinterpret_cast<const uint2*>(sm.q + h * kHeadDim);
                float partial[kFlashKeysPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2 q2 = q_row[32 * j + lane];
                    const float q0 = half_bits_to_float(q2.x & 0xffffu);
                    const float q1 = half_bits_to_float(q2.x >> 16);
                    const float q2f = half_bits_to_float(q2.y & 0xffffu);
                    const float q3 = half_bits_to_float(q2.y >> 16);
#pragma unroll
                    for (int r = 0; r < kFlashKeysPerWarp; ++r) {
                        partial[r] = fmaf(q0, k_regs[r][4 * j + 0], partial[r]);
                        partial[r] = fmaf(q1, k_regs[r][4 * j + 1], partial[r]);
                        partial[r] = fmaf(q2f, k_regs[r][4 * j + 2], partial[r]);
                        partial[r] = fmaf(q3, k_regs[r][4 * j + 3], partial[r]);
                    }
                }
                const float total = flash_reduce4(partial[0], partial[1], partial[2], partial[3], lane);
                if ((lane & 7) == 0) {
                    const int r = 2 * ((lane >> 4) & 1) + ((lane >> 3) & 1);
                    sm.scores[h * kFlashTileKeys + key_base + r] = ((warp_bits >> r) & 1u) ? total * a.scale : neg_inf;
                }
            }
        }
        __syncthreads();  // (T2) scores ready

        // ---- Phase B: online softmax; warp w handles heads w, w + 8; lane = key in tile ----
#pragma unroll
        for (int r = 0; r < kHeadsPerWarp; ++r) {
            const int h = warp + kWarpsPerBlock * r;
            const float s = sm.scores[h * kFlashTileKeys + lane];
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
            sm.prob[lane * kProbStride + h] = p;
            if (lane == 0) {
                sm.rescale[h] = rescale;
            }
        }
        __syncthreads();  // (T3) probabilities ready

        // ---- Phase C: acc[h][2t..2t+1] = acc * rescale + sum_key p[key][h] * V[key][2t..2t+1] ----
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float rescale = sm.rescale[h];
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
            if (cold_tile) {
                flash_load_v_cold<G>(sm, kk, tid, v0, v1);
            } else {
                flash_load_v_fp16(a, kv, k0 + kk, tid, v0, v1);
            }
            const float4* p_row = reinterpret_cast<const float4*>(sm.prob + kk * kProbStride);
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
        // The next processed tile starts with barrier T0, so no thread can overwrite the tile / probability
        // buffers while another is still in phase C.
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

// grid = (num_chunks, n_kv_heads, nodes), block = 256, static smem = sizeof(FlashSmem<G>) (<= 36 KB).
template <int G>
__global__ void __launch_bounds__(kThreads) flash_partial_kernel(FlashArgs a) {
    static_assert(G == 8 || G == 16, "GQA group must be 8 or 16");
    const int node = static_cast<int>(blockIdx.z);
    if (a.valid_nodes != nullptr && node >= *a.valid_nodes) {
        return;  // block-uniform, before any barrier
    }
    __shared__ __align__(16) FlashSmem<G> sm;
    const int chunk = static_cast<int>(blockIdx.x);
    const int kv = static_cast<int>(blockIdx.y);
    const int k_begin = chunk * a.chunk_keys;
    const int k_end = imin(k_begin + a.chunk_keys, a.n_keys);
    flash_node_pass<G>(a, sm, node, kv, chunk, k_begin, k_end);
}

// Merge: grid = nodes * 16, block = 256, smem = 4 KB weights + 2 KB combine + 32 B. One block per (node, q head).
// out = sum_c exp(m_c - M) acc_c / sum_c exp(m_c - M) l_c, with chunks of m_c = -inf contributing 0.
// The chunk loop is spread over two thread groups (each thread owns 4 dims through 128-bit loads) with 4 loads
// in flight per thread, instead of one dependent load per chunk.
__global__ void __launch_bounds__(kThreads)
    flash_merge_kernel(const float2* ws_ml, const float* ws_acc, __half* out, int num_chunks,
                       const int* valid_nodes) {
    __shared__ float s_weight[kMaxMergeChunks];
    __shared__ float s_red[kWarpsPerBlock];
    __shared__ __align__(16) float4 s_part[kHeadDim / 4];
    const int row = static_cast<int>(blockIdx.x);  // node * 16 + q head
    if (valid_nodes != nullptr && row / kQHeads >= *valid_nodes) {
        return;  // block-uniform, before any barrier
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

    const int group = tid >> 7;  // 0 / 1: even / odd chunks
    const int v4 = tid & 127;    // dims 4 v4 .. 4 v4 + 3
    const float4* acc_row = reinterpret_cast<const float4*>(ws_acc + static_cast<size_t>(row) * num_chunks * kHeadDim);
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 4
    for (int c = group; c < num_chunks; c += 2) {
        const float weight = s_weight[c];
        const float4 v = acc_row[static_cast<size_t>(c) * (kHeadDim / 4) + v4];  // chunks of weight 0 hold zeros
        o.x = fmaf(weight, v.x, o.x);
        o.y = fmaf(weight, v.y, o.y);
        o.z = fmaf(weight, v.z, o.z);
        o.w = fmaf(weight, v.w, o.w);
    }
    if (group == 1) {
        s_part[v4] = o;
    }
    __syncthreads();
    if (group == 0) {
        const float4 other = s_part[v4];
        const float inv = total > 0.0f ? 1.0f / total : 0.0f;  // fully masked row -> zeros
        __half* dst = out + static_cast<size_t>(row) * kHeadDim + 4 * v4;
        dst[0] = __float2half_rn((o.x + other.x) * inv);
        dst[1] = __float2half_rn((o.y + other.y) * inv);
        dst[2] = __float2half_rn((o.z + other.z) * inv);
        dst[3] = __float2half_rn((o.w + other.w) * inv);
    }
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

// Rows per warp. GEMV (4 / 8 / 16 rows per CTA of 2 warps x RPW): fewer rows per warp for small matrices so that
// the 704-row MoE shapes still launch >= 176 CTAs; GEMM (CTA = 4 warps x RPW).
int gemv_rows_per_warp(int rows, int cols) {
    if (rows < 1536) return 1;
    if (rows < 6144) return cols >= 8192 ? 1 : 2;
    return 4;
}
int gemm_rows_per_warp(int rows) { return rows < 2048 ? 1 : 2; }

template <int RPW>
void launch_w4_gemv(const W4Matrix& w, const __half* x, __half* y, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>((w.rows + kGemvWarps * RPW - 1) / (kGemvWarps * RPW)));
    const dim3 block(kGemvThreads);
    QLOTH_LAUNCH(w4_gemv_kernel<RPW>, grid, block, 0, stream)(w, x, y);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

template <int B, int RPW, int kWarps = kGemmWarps>
void launch_w4_gemm(const W4Matrix& w, const __half* x, __half* y, cudaStream_t stream) {
    constexpr int kCfg = gemm_cfg(B, RPW, kWarps);
    const dim3 grid(static_cast<unsigned int>((w.rows + kWarps * RPW - 1) / (kWarps * RPW)));
    const dim3 block(kWarps * 32);
    QLOTH_LAUNCH(w4_gemm_kernel<kCfg>, grid, block, 0, stream)(w, x, y);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

template <int B, int RPW, int kWarps = kGemmWarps>
void launch_w4_rmsnorm_gemm(const W4Matrix& w, const __half* x, const __half* norm_weight, __half* y, float eps,
                            cudaStream_t stream) {
    constexpr int kCfg = gemm_cfg(B, RPW, kWarps);
    const dim3 grid(static_cast<unsigned int>((w.rows + kWarps * RPW - 1) / (kWarps * RPW)));
    const dim3 block(kWarps * 32);
    QLOTH_LAUNCH(w4_rmsnorm_gemm_kernel<kCfg>, grid, block, 0, stream)(w, x, norm_weight, y, eps);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

template <int B>
void dispatch_w4_gemm(const W4Matrix& w, const __half* x, __half* y, int rows_per_warp, cudaStream_t stream) {
    const int rpw = rows_per_warp != 0 ? rows_per_warp : gemm_rows_per_warp(w.rows);
    const bool wide = (B >= 8) && (w.rows >= 1536);
    switch (rpw) {
        case 1:
            if (wide) launch_w4_gemm<B, 1, 8>(w, x, y, stream);
            else launch_w4_gemm<B, 1, 4>(w, x, y, stream);
            break;
        case 2:
            if (wide) launch_w4_gemm<B, 2, 8>(w, x, y, stream);
            else launch_w4_gemm<B, 2, 4>(w, x, y, stream);
            break;
        default: throw std::invalid_argument("w4_gemm_ex: rows_per_warp must be 0, 1 or 2 for batch > 1");
    }
}

template <int B>
void dispatch_w4_rmsnorm_gemm(const W4Matrix& w, const __half* x, const __half* norm_weight, __half* y, float eps,
                              int rows_per_warp, cudaStream_t stream) {
    const int rpw = rows_per_warp != 0 ? rows_per_warp : gemm_rows_per_warp(w.rows);
    const bool wide = (B >= 8) && (w.rows >= 1536);
    switch (rpw) {
        case 1:
            if (wide) launch_w4_rmsnorm_gemm<B, 1, 8>(w, x, norm_weight, y, eps, stream);
            else launch_w4_rmsnorm_gemm<B, 1, 4>(w, x, norm_weight, y, eps, stream);
            break;
        case 2:
            if (wide) launch_w4_rmsnorm_gemm<B, 2, 8>(w, x, norm_weight, y, eps, stream);
            else launch_w4_rmsnorm_gemm<B, 2, 4>(w, x, norm_weight, y, eps, stream);
            break;
        default: throw std::invalid_argument("rmsnorm_w4_gemm_ex: rows_per_warp must be 0, 1 or 2");
    }
}

template <int G>
void launch_flash_partial(const FlashArgs& args, int num_chunks, int n_kv_heads, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(num_chunks), static_cast<unsigned int>(n_kv_heads),
                    static_cast<unsigned int>(args.nodes));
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
        throw std::invalid_argument("flash_decode: invalid arguments");
    }
    if ((kv.cold_pages > 0 && kv.cold == nullptr) || (kv.hot_tokens > 0 && kv.hot == nullptr) ||
        (kv.tree_slots > 0 && kv.tree == nullptr)) {
        throw std::invalid_argument("flash_decode: null KV storage");
    }
    if (kv.cold_pages > 0 && (reinterpret_cast<uintptr_t>(kv.cold) & 15u) != 0) {
        throw std::invalid_argument("flash_decode: cold pages must be 16-byte aligned (staged with 128-bit loads)");
    }
    const int n_keys = flash_decode_key_count(kv);
    if (n_keys == 0) {
        return 0;
    }
    *num_chunks_out = flash_decode_num_chunks(n_keys, chunk_keys);
    if (*num_chunks_out > kMaxMergeChunks) {
        throw std::invalid_argument("flash_decode: chunk_keys too small (more than 1024 chunks)");
    }
    if (workspace == nullptr || workspace_bytes < flash_decode_workspace_bytes(nodes, *num_chunks_out)) {
        throw std::invalid_argument("flash_decode: workspace too small");
    }
    return n_keys;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public host API.
// ---------------------------------------------------------------------------
void w4_gemm_ex(const W4Matrix& w, const __half* x, __half* y, int batch, int rows_per_warp, cudaStream_t stream) {
    validate_matrix(w);
    if (x == nullptr || y == nullptr) {
        throw std::invalid_argument("w4_gemm: null activation pointer");
    }
    switch (batch) {
        case 1: {
            const int rpw = rows_per_warp != 0 ? rows_per_warp : gemv_rows_per_warp(w.rows, w.cols);
            switch (rpw) {
                case 1: launch_w4_gemv<1>(w, x, y, stream); break;
                case 2: launch_w4_gemv<2>(w, x, y, stream); break;
                case 4: launch_w4_gemv<4>(w, x, y, stream); break;
                default: throw std::invalid_argument("w4_gemm_ex: rows_per_warp must be 0, 1, 2 or 4 for batch 1");
            }
            break;
        }
        case 4: dispatch_w4_gemm<4>(w, x, y, rows_per_warp, stream); break;
        case 8: dispatch_w4_gemm<8>(w, x, y, rows_per_warp, stream); break;
        case 16: dispatch_w4_gemm<16>(w, x, y, rows_per_warp, stream); break;
        default: throw std::invalid_argument("w4_gemm: batch must be 1, 4, 8 or 16");
    }
}

void w4_gemm(const W4Matrix& w, const __half* x, __half* y, int batch, cudaStream_t stream) {
    w4_gemm_ex(w, x, y, batch, 0, stream);
}

void rmsnorm_w4_gemm_ex(const W4Matrix& w, const __half* x, const __half* norm_weight, __half* y, int batch,
                        float eps, int rows_per_warp, cudaStream_t stream) {
    validate_matrix(w);
    if (x == nullptr || norm_weight == nullptr || y == nullptr) {
        throw std::invalid_argument("rmsnorm_w4_gemm: null pointer");
    }
    switch (batch) {
        case 1: dispatch_w4_rmsnorm_gemm<1>(w, x, norm_weight, y, eps, rows_per_warp, stream); break;
        case 4: dispatch_w4_rmsnorm_gemm<4>(w, x, norm_weight, y, eps, rows_per_warp, stream); break;
        case 8: dispatch_w4_rmsnorm_gemm<8>(w, x, norm_weight, y, eps, rows_per_warp, stream); break;
        case 16: dispatch_w4_rmsnorm_gemm<16>(w, x, norm_weight, y, eps, rows_per_warp, stream); break;
        default: throw std::invalid_argument("rmsnorm_w4_gemm: batch must be 1, 4, 8 or 16");
    }
}

void rmsnorm_w4_gemm(const W4Matrix& w, const __half* x, const __half* norm_weight, __half* y, int batch, float eps,
                     cudaStream_t stream) {
    rmsnorm_w4_gemm_ex(w, x, norm_weight, y, batch, eps, 0, stream);
}

void rmsnorm(const __half* x, const __half* weight, __half* y, int rows, int n, float eps, const int* valid_rows,
             cudaStream_t stream) {
    if (x == nullptr || weight == nullptr || y == nullptr || rows <= 0 || n <= 0) {
        throw std::invalid_argument("rmsnorm: invalid arguments");
    }
    const dim3 grid(static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreads);
    QLOTH_LAUNCH(rmsnorm_kernel, grid, block, 0, stream)(x, weight, y, rows, n, eps, valid_rows);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

void geglu(const __half* gate, const __half* up, __half* out, int rows, int n, const int* valid_rows,
           cudaStream_t stream) {
    if (gate == nullptr || up == nullptr || out == nullptr || rows <= 0 || n <= 0) {
        throw std::invalid_argument("geglu: invalid arguments");
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n);
    const size_t wanted_blocks = (total / 8 + kThreads - 1) / kThreads;
    const dim3 grid(static_cast<unsigned int>(std::max<size_t>(1, std::min<size_t>(wanted_blocks, 2048))));
    const dim3 block(kThreads);
    QLOTH_LAUNCH(geglu_kernel, grid, block, 0, stream)(gate, up, out, rows, n, valid_rows);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

void softcap(const float* logits, float* out, int n, cudaStream_t stream) {
    if (logits == nullptr || out == nullptr || n <= 0 || (reinterpret_cast<uintptr_t>(logits) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(out) & 15u) != 0) {
        throw std::invalid_argument("softcap: invalid arguments (pointers must be 16-byte aligned)");
    }
    const dim3 grid(static_cast<unsigned int>(std::max(1, std::min((n + 1023) / 1024, 1024))));
    const dim3 block(kThreads);
    QLOTH_LAUNCH(softcap_kernel, grid, block, 0, stream)(logits, out, n);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

size_t argmax_workspace_bytes() { return static_cast<size_t>(kArgmaxBlocks) * (sizeof(float) + sizeof(int)); }

void argmax(const float* logits, int n, int* out, void* workspace, cudaStream_t stream) {
    if (logits == nullptr || out == nullptr || workspace == nullptr || n <= 0 ||
        (reinterpret_cast<uintptr_t>(logits) & 15u) != 0) {
        throw std::invalid_argument("argmax: invalid arguments (logits must be 16-byte aligned)");
    }
    float* part_val = static_cast<float*>(workspace);
    int* part_idx = reinterpret_cast<int*>(part_val + kArgmaxBlocks);
    const dim3 grid(static_cast<unsigned int>(kArgmaxBlocks));
    const dim3 block(kThreads);
    QLOTH_LAUNCH(argmax_partial_kernel, grid, block, 0, stream)(logits, n, part_val, part_idx);
    QLOTH_CUDA_CHECK(cudaGetLastError());
    QLOTH_LAUNCH(argmax_final_kernel, dim3(1), block, 0, stream)(part_val, part_idx, kArgmaxBlocks, out);
    QLOTH_CUDA_CHECK(cudaGetLastError());
}

size_t flash_decode_workspace_bytes(int nodes, int num_chunks) {
    if (nodes <= 0 || num_chunks <= 0) {
        return 0;
    }
    const size_t acc_bytes =
        static_cast<size_t>(nodes) * kQHeads * static_cast<size_t>(num_chunks) * kHeadDim * sizeof(float);
    return flash_ml_bytes(nodes, num_chunks) + acc_bytes;
}

int flash_decode_key_count(const TieredKVView& kv) {
    return kv.cold_pages * kPageTokens + kv.hot_tokens + kv.tree_slots;
}

int flash_decode_num_chunks(int n_keys, int chunk_keys) {
    return chunk_keys > 0 ? (n_keys + chunk_keys - 1) / chunk_keys : 0;
}

// Split heuristic. Grid is (chunks, kv_heads, nodes), so target ~3 CTAs/SM total across (kv_heads * nodes)
// while keeping merge overhead tiny (split_cap <= 256 for B<=4, <= 64 for B>4).
int flash_decode_choose_chunk_keys(int n_keys, int nodes, int n_kv_heads, int sm_count) {
    const int kv_heads = std::max(1, n_kv_heads);
    const int eff_nodes = std::max(1, nodes);
    const int split_cap = eff_nodes > 4 ? 64 : 256;
    const int par = kv_heads * eff_nodes;
    const int wanted = std::max(1, std::min(split_cap, (3 * std::max(sm_count, 1) + par - 1) / par));
    int chunk = (n_keys + wanted - 1) / wanted;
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
    args.nodes = nodes;
    if (kv.n_kv_heads == 1) {
        launch_flash_partial<16>(args, num_chunks, kv.n_kv_heads, stream);
    } else {
        launch_flash_partial<8>(args, num_chunks, kv.n_kv_heads, stream);
    }
}

void flash_decode_merge(int nodes, int num_chunks, void* workspace, __half* out, const int* valid_nodes,
                        cudaStream_t stream) {
    if (nodes < 1 || nodes > kMaxTreeNodes || num_chunks < 1 || num_chunks > kMaxMergeChunks || workspace == nullptr ||
        out == nullptr) {
        throw std::invalid_argument("flash_decode_merge: invalid arguments");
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
        throw std::invalid_argument("flash_decode: null output");
    }
    int num_chunks = 0;
    const int n_keys = flash_validate(kv, q, anc_mask, nodes, chunk_keys, workspace, workspace_bytes, &num_chunks);
    if (n_keys == 0) {
        QLOTH_CUDA_CHECK(
            cudaMemsetAsync(out, 0, static_cast<size_t>(nodes) * kQHeads * kHeadDim * sizeof(__half), stream));
        return;
    }
    flash_decode_partial(kv, q, anc_mask, nodes, attn_scale, chunk_keys, workspace, workspace_bytes, valid_nodes, stream);
    flash_decode_merge(nodes, num_chunks, workspace, out, valid_nodes, stream);
}

}  // namespace qloth::v2::cuda
