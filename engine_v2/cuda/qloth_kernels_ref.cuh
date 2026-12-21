#pragma once
// Qloth-Engine v2 -- scalar reference kernels (verified 8aba759 implementations).
//
// Same signatures and data layouts as qloth_kernels.cuh, in namespace qloth::v2::cuda::ref. They exist
// as device-side correctness oracles (optimised kernel vs. reference kernel on identical inputs) and as
// the baseline in the roofline report. The workspace layout of ref::flash_decode is identical to the
// optimised kernel's, but it is deliberately sized for the reference's own (larger) split count.

#include "qloth_kernels.cuh"

namespace qloth::v2::cuda::ref {

void w4_gemm(const W4Matrix& w, const __half* x, __half* y, int batch, cudaStream_t stream);
void rmsnorm_w4_gemm(const W4Matrix& w, const __half* x, const __half* norm_weight, __half* y, int batch,
                     float eps, cudaStream_t stream);

// The 8aba759 split heuristic: ~4 CTAs per SM, 342 splits at 32k keys.
int flash_decode_choose_chunk_keys(int n_keys, int nodes, int n_kv_heads, int sm_count);

// Stage 1 (grid = chunks x kv heads x nodes) and stage 2 (LSE merge) of the reference flash decode.
void flash_decode_partial(const TieredKVView& kv, const __half* q, const uint16_t* anc_mask, int nodes,
                          float attn_scale, int chunk_keys, void* workspace, size_t workspace_bytes,
                          const int* valid_nodes, cudaStream_t stream);
void flash_decode_merge(int nodes, int num_chunks, void* workspace, __half* out, const int* valid_nodes,
                        cudaStream_t stream);
void flash_decode(const TieredKVView& kv, const __half* q, const uint16_t* anc_mask, int nodes, float attn_scale,
                  int chunk_keys, void* workspace, size_t workspace_bytes, __half* out, const int* valid_nodes,
                  cudaStream_t stream);

}  // namespace qloth::v2::cuda::ref
