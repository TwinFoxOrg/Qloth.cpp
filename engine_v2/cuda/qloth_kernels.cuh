#pragma once
// Qloth-Engine v2 -- Gemma-4 decode CUDA kernels (host API).
//
// Contracts (plan.md): C1 W4A16 weight blocks, C3 spec-tree masks, C4 tiered
// k_eq_v KV cache.  All activations are FP16, all accumulation is FP32.
//
// Device data layouts used by the attention path
//   cold pages : [kv_head][page][kKVPageBytes]   page = [256*320 nibble bytes |
//                256*5 f16 scales | 256*5 f16 zeros]  (C4, low nibble = even value)
//   hot tokens : [kv_head][hot_token][640] half  = [V 512 | K_R 128]
//   tree slots : [kv_head][node][640] half       (16 slots, slot == node index)
//   queries    : [node][16 q heads][512] half
//   output     : [node][16 q heads][512] half
// Key order seen by the softmax: cold tokens, hot tokens, visible tree slots.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qloth::v2::cuda {

// ---------------------------------------------------------------------------
// Constants shared by kernels, host wrappers and the bench.
// ---------------------------------------------------------------------------
inline constexpr int kHeadDim = 512;        // global-attention head dim
inline constexpr int kKRDim = 128;          // rotated K coordinates stored per token
inline constexpr int kKVStride = 640;       // halves per (kv_head, token): [V 512 | K_R 128]
inline constexpr int kRotSpan = 64;         // width of each rotated K span
inline constexpr int kRotOffset2 = 256;     // start of the second rotated span
inline constexpr int kPageTokens = 256;     // tokens per cold page
inline constexpr int kColdTokenBytes = 320; // packed nibble bytes per cold token (640 values)
inline constexpr int kKVGroup = 128;        // values per cold quantisation group
inline constexpr int kKVGroupsPerToken = 5; // 640 / 128
inline constexpr size_t kColdNibbleBytes = static_cast<size_t>(kPageTokens) * kColdTokenBytes;
inline constexpr size_t kColdMetaBytes = static_cast<size_t>(kPageTokens) * kKVGroupsPerToken * 2;
inline constexpr size_t kKVPageBytes = kColdNibbleBytes + 2 * kColdMetaBytes;  // 87040
inline constexpr int kQHeads = 16;
inline constexpr int kMaxTreeNodes = 16;
inline constexpr int kMaxMergeChunks = 1024; // split-K upper bound (merge kernel smem)
inline constexpr float kRmsNormEps = 1e-6f;
inline constexpr float kSoftcap = 30.0f;

// ---------------------------------------------------------------------------
// Error handling.
// ---------------------------------------------------------------------------
class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline void check(cudaError_t status, const char* what, const char* file, int line) {
    if (status != cudaSuccess) {
        throw Error(std::string(what) + " failed: " + cudaGetErrorString(status) + " (" + file +
                    ":" + std::to_string(line) + ")");
    }
}

#define QLOTH_CUDA_CHECK(expr) ::qloth::v2::cuda::check((expr), #expr, __FILE__, __LINE__)

// QLOTH_LAUNCH(kernel, grid, block, smem_bytes, stream)(args...)
// nvcc: kernel<<<grid, block, smem, stream>>>(args...).
// Host shim: ::qloth_shim::launch() returns a functor that calls `kernel(args...)`, so g++
// still type-checks every kernel argument. (The kernel name must not contain a top-level comma.)
#ifdef __CUDACC__
#define QLOTH_LAUNCH(kernel, grid, block, smem, stream) kernel<<<(grid), (block), (smem), (stream)>>>
#else
#define QLOTH_LAUNCH(kernel, grid, block, smem, stream)                                      \
    ::qloth_shim::launch((grid), (block), (smem), (stream), [](auto&&... kernel_args) {       \
        kernel(static_cast<decltype(kernel_args)&&>(kernel_args)...);                          \
    })
#endif

// ---------------------------------------------------------------------------
// W4A16 weight matrix (C1).
// ---------------------------------------------------------------------------
// Block layout for R rows, C cols, group G, P = round_up(C, G), NG = P / G:
//   [0, R*P/2)        packed nibbles, row stride P/2 bytes, low nibble first
//   scales_off        = align64(R*P/2)        : R*NG f16
//   zeros_off         = scales_off + align64(R*NG*2) : R*NG f16
// Tail columns c in [C, P) hold q = 0 and are never multiplied.
struct W4Matrix {
    const unsigned char* packed;  // 16-byte aligned
    const __half* scales;         // [rows][padded_cols / group]
    const __half* zeros;          // [rows][padded_cols / group]
    int rows;
    int cols;                     // logical columns (reduction length)
    int padded_cols;              // round_up(cols, group)
    int group;                    // 64 or 128
    int group_shift;              // log2(group)
};

inline size_t w4_align64(size_t value) { return (value + 63) & ~static_cast<size_t>(63); }

inline int w4_padded_cols(int cols, int group) { return (cols + group - 1) / group * group; }

inline size_t w4_scales_offset(int rows, int cols, int group) {
    return w4_align64(static_cast<size_t>(rows) * static_cast<size_t>(w4_padded_cols(cols, group)) / 2);
}

inline size_t w4_zeros_offset(int rows, int cols, int group) {
    const size_t groups = static_cast<size_t>(w4_padded_cols(cols, group) / group);
    return w4_scales_offset(rows, cols, group) + w4_align64(static_cast<size_t>(rows) * groups * 2);
}

// Total byte size of one W4A16 block (C1 nbytes).
inline size_t w4_nbytes(int rows, int cols, int group) {
    const size_t groups = static_cast<size_t>(w4_padded_cols(cols, group) / group);
    return w4_zeros_offset(rows, cols, group) + static_cast<size_t>(rows) * groups * 2;
}

// Precomputes section pointers from the base of a device W4A16 block.
inline W4Matrix w4_make_matrix(const void* base, int rows, int cols, int group) {
    if (base == nullptr || rows <= 0 || cols <= 0 || (group != 64 && group != 128)) {
        throw std::invalid_argument("w4_make_matrix: invalid arguments");
    }
    const unsigned char* bytes = static_cast<const unsigned char*>(base);
    W4Matrix m{};
    m.packed = bytes;
    m.scales = reinterpret_cast<const __half*>(bytes + w4_scales_offset(rows, cols, group));
    m.zeros = reinterpret_cast<const __half*>(bytes + w4_zeros_offset(rows, cols, group));
    m.rows = rows;
    m.cols = cols;
    m.padded_cols = w4_padded_cols(cols, group);
    m.group = group;
    m.group_shift = group == 64 ? 6 : 7;
    return m;
}

// ---------------------------------------------------------------------------
// Dense / elementwise kernels.
// ---------------------------------------------------------------------------
// y[b][r] = sum_c W[r][c] * x[b][c];  x [batch][cols], y [batch][rows], batch in {1,4,8,16}.
void w4_gemm(const W4Matrix& w, const __half* x, __half* y, int batch, cudaStream_t stream);
// Same, with an explicit rows-per-warp tile choice (0 = automatic, what w4_gemm uses): {1, 2, 4} for batch 1
// (GEMV), {1, 2} for batch 4 / 8 / 16. Exposed so the parity bench covers every instantiation.
void w4_gemm_ex(const W4Matrix& w, const __half* x, __half* y, int batch, int rows_per_warp, cudaStream_t stream);
inline void w4_gemv(const W4Matrix& w, const __half* x, __half* y, cudaStream_t stream) {
    w4_gemm(w, x, y, 1, stream);
}

// Gemma-4 RMSNorm: y = x / sqrt(mean(x^2) + eps) * (1 + weight); x, y [rows][n].
// valid_rows (device pointer, optional) limits the processed rows (graph replay).
void rmsnorm(const __half* x, const __half* weight, __half* y, int rows, int n, float eps,
             const int* valid_rows, cudaStream_t stream);

// Fused RMSNorm + W4A16 projection: y = W * rmsnorm(x); x [batch][w.cols].
// The normalised activations equal the separate rmsnorm() output bit for bit.
void rmsnorm_w4_gemm(const W4Matrix& w, const __half* x, const __half* norm_weight, __half* y,
                     int batch, float eps, cudaStream_t stream);
void rmsnorm_w4_gemm_ex(const W4Matrix& w, const __half* x, const __half* norm_weight, __half* y,
                        int batch, float eps, int rows_per_warp, cudaStream_t stream);

// out = gelu_tanh(gate) * up, all [rows][n]; out may alias gate or up.
void geglu(const __half* gate, const __half* up, __half* out, int rows, int n,
           const int* valid_rows, cudaStream_t stream);

// logits-out = 30 * tanh(logits / 30); in-place (out == logits) allowed. 16-byte aligned pointers.
void softcap(const float* logits, float* out, int n, cudaStream_t stream);

// Bytes of device scratch required by argmax().
size_t argmax_workspace_bytes();
// *out = lowest index of the maximum of logits[0, n); workspace is device memory.
void argmax(const float* logits, int n, int* out, void* workspace, cudaStream_t stream);

// ---------------------------------------------------------------------------
// Tiered k_eq_v flash decode (split-K).
// ---------------------------------------------------------------------------
struct TieredKVView {
    const unsigned char* cold;  // [n_kv_heads][cold_stride_pages][kKVPageBytes], 16-byte aligned
    const __half* hot;          // [n_kv_heads][hot_stride_tokens][640]
    const __half* tree;         // [n_kv_heads][16][640]
    int n_kv_heads;             // 1 (GQA16) or 2 (GQA8)
    int cold_pages;             // valid cold pages per kv head
    int cold_stride_pages;      // allocated pages per kv head (>= cold_pages)
    int hot_tokens;             // valid hot tokens per kv head
    int hot_stride_tokens;      // allocated hot tokens per kv head (>= hot_tokens)
    int tree_slots;             // scratch slots in use (<= 16)
};

// Bytes of device workspace for nodes x 16 heads x num_chunks partial results.
size_t flash_decode_workspace_bytes(int nodes, int num_chunks);
// Total keys visible to the kernel = cold + hot + tree_slots.
int flash_decode_key_count(const TieredKVView& kv);
int flash_decode_num_chunks(int n_keys, int chunk_keys);
// Picks a multiple-of-32 chunk size: ~2 CTAs per SM, at most 128 splits (64 when nodes > 4), >= 64 keys per
// split (32k keys -> 256-key chunks). One CTA = (chunk, kv head) walks all `nodes` over its key range.
int flash_decode_choose_chunk_keys(int n_keys, int nodes, int n_kv_heads, int sm_count);

// anc_mask: device uint16_t[nodes] (bit j = tree slot j is ancestor-or-self).
// valid_nodes: optional device int; nodes >= *valid_nodes are skipped (graph replay).
// chunk_keys must be a positive multiple of 32.
void flash_decode(const TieredKVView& kv, const __half* q, const uint16_t* anc_mask, int nodes,
                  float attn_scale, int chunk_keys, void* workspace, size_t workspace_bytes,
                  __half* out, const int* valid_nodes, cudaStream_t stream);

// The two stages of flash_decode, exposed for per-stage timing: stage 1 = split-K partial results into the
// workspace, stage 2 = log-sum-exp merge into `out`. flash_decode() == partial + merge (merge is skipped by
// both when the cache is empty: flash_decode then just zero-fills `out`; call merge only for n_keys > 0).
void flash_decode_partial(const TieredKVView& kv, const __half* q, const uint16_t* anc_mask, int nodes,
                          float attn_scale, int chunk_keys, void* workspace, size_t workspace_bytes,
                          const int* valid_nodes, cudaStream_t stream);
void flash_decode_merge(int nodes, int num_chunks, void* workspace, __half* out, const int* valid_nodes,
                        cudaStream_t stream);

}  // namespace qloth::v2::cuda
