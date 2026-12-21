// qloth_v2_cuda_bench -- parity and roofline benchmark for the Qloth-Engine v2 CUDA kernels.
//
//   qloth_v2_cuda_bench --mode parity|roofline|all [--json PATH] [--iters N] [--quick] [--tiny]
//
// Parity: `PARITY <name> max_abs=<f> rel_rms=<f> PASS|FAIL` per case, exit code 0 iff all PASS, final line
//   `PARITY_SUMMARY total=N failed=M`. Two oracles per case:
//     (1) double-accumulated CPU references on FP16-rounded inputs, and
//     (2) the verified scalar `ref::` device kernels (qloth_kernels_ref.cu): optimised-vs-reference on the
//         same device buffers (`*_vs_ref` cases), for every tile / chunk variant.
//   Tolerances (vs. CPU references):
//     GEMV/GEMM, fused norm+GEMM : rel_rms < 2e-3   (device output is rounded to FP16: ~3e-4)
//     optimised vs. ref kernel   : rel_rms < 1e-3   (accumulation order only)
//     RMSNorm / GeGLU            : rel_rms < 1e-3
//     flash decode               : max_abs < 2e-3 and rel_rms < 2e-3 (dominated by FP16 output rounding)
//     softcap                    : max_abs < 1e-4;  argmax: exact index (lowest index on ties)
//     graph replay vs. eager     : bit-exact
//   Edge / fuzz coverage: cols % 32 != 0 and odd cols, tail shapes 704 / 2112, group 64 / 128, B = 1/4/8/16,
//   every rows-per-warp tile, small random seeds, empty / all-masked tree chunks, ring-wrapped sliding windows,
//   16 tree nodes in one CTA.
// Roofline: weight / KV bytes per second against 2 * memoryClockRate * busWidth / 8, plus the `*_ref` kernels.
//   --tiny shrinks the roofline shapes (smoke test for the CPU emulator).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "qloth_bench_reference.hpp"
#include "qloth_graph_runner.cuh"
#include "qloth_kernels.cuh"
#include "qloth_kernels_ref.cuh"

namespace cu = qloth::v2::cuda;
using namespace qloth::v2::bench;

namespace {

static_assert(qloth::v2::kv_page_bytes == cu::kKVPageBytes, "device and host KV page layouts must match");

// ---------------------------------------------------------------------------
// Command line, device information, report plumbing.
// ---------------------------------------------------------------------------
struct Options {
    std::string mode = "all";
    std::string json_path;
    int iters = 200;
    bool quick = false;
    bool tiny = false;
};

struct DeviceInfo {
    int device = 0;
    int sm_count = 0;
    int l2_bytes = 0;
    double peak_gbps = 0.0;
    std::string name;
};

DeviceInfo query_device() {
    DeviceInfo info;
    QLOTH_CUDA_CHECK(cudaGetDevice(&info.device));
    cudaDeviceProp prop{};
    QLOTH_CUDA_CHECK(cudaGetDeviceProperties(&prop, info.device));
    info.name = prop.name;
    QLOTH_CUDA_CHECK(cudaDeviceGetAttribute(&info.sm_count, cudaDevAttrMultiProcessorCount, info.device));
    QLOTH_CUDA_CHECK(cudaDeviceGetAttribute(&info.l2_bytes, cudaDevAttrL2CacheSize, info.device));
    int memory_clock_khz = 0;
    int bus_width_bits = 0;
    QLOTH_CUDA_CHECK(cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, info.device));
    QLOTH_CUDA_CHECK(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, info.device));
    // DDR: 2 transfers per memory clock.
    info.peak_gbps = 2.0 * static_cast<double>(memory_clock_khz) * 1e3 * static_cast<double>(bus_width_bits) / 8.0 / 1e9;
    return info;
}

class ParityReport {
public:
    void record(const std::string& name, const ErrorStats& stats, bool pass) {
        std::printf("PARITY %s max_abs=%.6g rel_rms=%.6g %s\n", name.c_str(), stats.max_abs, stats.rel_rms,
                    pass ? "PASS" : "FAIL");
        std::fflush(stdout);
        ++total_;
        if (!pass) {
            ++failed_;
        }
    }
    void record_rel(const std::string& name, const ErrorStats& stats, double rel_tolerance) {
        record(name, stats, std::isfinite(stats.rel_rms) && stats.rel_rms < rel_tolerance);
    }
    bool all_passed() const { return failed_ == 0 && total_ > 0; }
    int total() const { return total_; }
    int failed() const { return failed_; }

private:
    int total_ = 0;
    int failed_ = 0;
};

std::vector<float> gaussian(size_t count, float stddev, Rng& rng) {
    std::vector<float> values(count);
    for (float& v : values) {
        v = stddev * rng.normal();
    }
    return values;
}

void sync_device() { QLOTH_CUDA_CHECK(cudaDeviceSynchronize()); }

std::vector<float> download_half(const DeviceBuffer<uint16_t>& buffer, size_t count) {
    return from_half_bits(buffer.download(count));
}

// ---------------------------------------------------------------------------
// GEMV / GEMM parity: optimised kernel vs. the CPU double-precision reference AND vs. the scalar
// `ref::` device kernel (the verified 8aba759 implementation) on identical inputs.
// ---------------------------------------------------------------------------
struct Shape {
    int rows;
    int cols;
    int group;
};

std::string shape_name(const Shape& s) {
    return std::to_string(s.rows) + "x" + std::to_string(s.cols) + "_G" + std::to_string(s.group);
}

constexpr double kNewVsRefRelTol = 1e-3;  // both outputs are FP16-rounded: differences are accumulation order only

// Tile choices exercised per batch size: 0 = automatic (what production calls use), others force the
// rows-per-warp instantiation so every kernel variant is validated on every shape.
std::vector<int> gemm_tiles(int batch) { return batch == 1 ? std::vector<int>{0, 1, 2, 4} : std::vector<int>{0, 1, 2}; }

void run_gemm_case(ParityReport& report, Rng& rng, const Shape& shape, int batch, const std::vector<int>& tiles,
                   const std::string& prefix = "") {
    const std::vector<float> weights = gaussian(static_cast<size_t>(shape.rows) * shape.cols, 0.05f, rng);
    const std::vector<uint8_t> blob = pack_w4a16(weights, shape.rows, shape.cols, shape.group);
    const std::vector<float> dequantized = dequantize_w4a16(blob, shape.rows, shape.cols, shape.group);
    const std::vector<float> x = random_half_values(static_cast<size_t>(batch) * shape.cols, 1.0f, rng);

    DeviceBuffer<uint8_t> d_weights(blob.size());
    d_weights.upload(blob);
    DeviceBuffer<uint16_t> d_x(x.size());
    d_x.upload(to_half_bits(x));
    DeviceBuffer<uint16_t> d_y(static_cast<size_t>(batch) * shape.rows);
    DeviceBuffer<uint16_t> d_y_ref(static_cast<size_t>(batch) * shape.rows);
    d_y_ref.zero();

    const cu::W4Matrix matrix = cu::w4_make_matrix(d_weights.get(), shape.rows, shape.cols, shape.group);
    const std::vector<float> expected = reference_gemm(dequantized, x, shape.rows, shape.cols, batch);
    const std::string base = prefix + (batch == 1 ? "gemv" : "gemm") + "_B" + std::to_string(batch) + "_" + shape_name(shape);

    cu::ref::w4_gemm(matrix, as_half(d_x), as_half(d_y_ref), batch, nullptr);
    sync_device();
    const std::vector<float> y_ref = download_half(d_y_ref, d_y_ref.size());
    report.record_rel(base + "_refkernel", compare(y_ref, expected), 2e-3);  // the oracle itself

    for (int tile : tiles) {
        d_y.zero();
        cu::w4_gemm_ex(matrix, as_half(d_x), as_half(d_y), batch, tile, nullptr);
        sync_device();
        const std::vector<float> y = download_half(d_y, d_y.size());
        const std::string name = base + (tile == 0 ? "" : "_rpw" + std::to_string(tile));
        report.record_rel(name, compare(y, expected), 2e-3);
        report.record_rel(name + "_vs_ref", compare(y, y_ref), kNewVsRefRelTol);
    }
}

void run_gemm_parity(ParityReport& report, Rng& rng, bool quick) {
    std::vector<Shape> shapes = {{64, 704, 128}, {64, 704, 64}, {96, 2112, 128}, {96, 2112, 64},
                                 {256, 3840, 128}, {128, 15360, 128}};
    std::vector<int> batches = {1, 4, 8, 16};
    if (quick) {
        shapes = {{64, 704, 128}, {64, 704, 64}, {96, 2112, 128}};
        batches = {1, 4, 16};
    }
    for (const Shape& shape : shapes) {
        for (int batch : batches) {
            run_gemm_case(report, rng, shape, batch, quick && batch != 1 ? std::vector<int>{0, 2} : gemm_tiles(batch));
        }
    }
    // Partial 32-column chunks (cols % 32 != 0): the q = 0 tail must meet a zero activation. cols = 200 keeps
    // the 128-bit activation path (cols % 8 == 0), cols = 100 / 37 force the scalar path; cols = 37 is also
    // shorter than one 32-column chunk row of the GEMV.
    for (const Shape& shape : {Shape{48, 100, 64}, Shape{40, 200, 128}, Shape{24, 37, 64}}) {
        for (int batch : {1, 4, 8}) {
            run_gemm_case(report, rng, shape, batch, quick && batch != 1 ? std::vector<int>{0, 2} : gemm_tiles(batch),
                          "tail_");
        }
    }
}

// Small random shapes with small seeds (rows 1..70, cols 1..330, group 64/128, every batch size): each is
// checked against the CPU reference and against the reference kernel.
void run_gemm_fuzz(ParityReport& report, bool quick) {
    const int count = quick ? 6 : 24;
    const int batches[4] = {1, 4, 8, 16};
    for (int seed = 1; seed <= count; ++seed) {
        Rng rng(static_cast<uint64_t>(seed));
        const Shape shape{1 + static_cast<int>(rng.next_u64() % 70), 1 + static_cast<int>(rng.next_u64() % 330),
                          (rng.next_u64() & 1u) != 0 ? 64 : 128};
        const int batch = batches[rng.next_u64() % 4];
        run_gemm_case(report, rng, shape, batch, {0, batch == 1 ? 2 : 1}, "fuzz" + std::to_string(seed) + "_");
    }
}

// ---------------------------------------------------------------------------
// RMSNorm (separate / fused) and GeGLU parity.
// ---------------------------------------------------------------------------
std::vector<float> make_norm_input(size_t count, Rng& rng) {
    std::vector<float> x = random_half_values(count, 1.5f, rng);
    for (size_t i = 7; i < x.size(); i += 97) {
        x[i] = round_to_half(x[i] * 12.0f);  // a few outliers like real residual streams
    }
    return x;
}

void run_rmsnorm_case(ParityReport& report, Rng& rng, int rows, int n) {
    const std::vector<float> x = make_norm_input(static_cast<size_t>(rows) * n, rng);
    const std::vector<float> weight = random_half_values(n, 0.2f, rng);
    DeviceBuffer<uint16_t> d_x(x.size());
    DeviceBuffer<uint16_t> d_w(weight.size());
    DeviceBuffer<uint16_t> d_y(x.size());
    d_x.upload(to_half_bits(x));
    d_w.upload(to_half_bits(weight));
    cu::rmsnorm(as_half(d_x), as_half(d_w), as_half(d_y), rows, n, cu::kRmsNormEps, nullptr, nullptr);
    sync_device();
    const ErrorStats stats =
        compare(download_half(d_y, x.size()), reference_rmsnorm(x, weight, rows, n, cu::kRmsNormEps));
    report.record_rel("rmsnorm_" + std::to_string(rows) + "x" + std::to_string(n), stats, 1e-3);
}

void run_fused_norm_case(ParityReport& report, Rng& rng, const Shape& shape, int batch, int tile = 0) {
    const std::vector<float> weights = gaussian(static_cast<size_t>(shape.rows) * shape.cols, 0.05f, rng);
    const std::vector<uint8_t> blob = pack_w4a16(weights, shape.rows, shape.cols, shape.group);
    const std::vector<float> dequantized = dequantize_w4a16(blob, shape.rows, shape.cols, shape.group);
    const std::vector<float> x = make_norm_input(static_cast<size_t>(batch) * shape.cols, rng);
    const std::vector<float> norm_weight = random_half_values(shape.cols, 0.2f, rng);

    DeviceBuffer<uint8_t> d_weights(blob.size());
    d_weights.upload(blob);
    DeviceBuffer<uint16_t> d_x(x.size());
    DeviceBuffer<uint16_t> d_nw(norm_weight.size());
    DeviceBuffer<uint16_t> d_xn(x.size());
    DeviceBuffer<uint16_t> d_y_separate(static_cast<size_t>(batch) * shape.rows);
    DeviceBuffer<uint16_t> d_y_fused(static_cast<size_t>(batch) * shape.rows);
    DeviceBuffer<uint16_t> d_y_fused_ref(static_cast<size_t>(batch) * shape.rows);
    d_x.upload(to_half_bits(x));
    d_nw.upload(to_half_bits(norm_weight));
    const cu::W4Matrix matrix = cu::w4_make_matrix(d_weights.get(), shape.rows, shape.cols, shape.group);

    cu::rmsnorm(as_half(d_x), as_half(d_nw), as_half(d_xn), batch, shape.cols, cu::kRmsNormEps, nullptr, nullptr);
    cu::w4_gemm_ex(matrix, as_half(d_xn), as_half(d_y_separate), batch, tile, nullptr);
    cu::rmsnorm_w4_gemm_ex(matrix, as_half(d_x), as_half(d_nw), as_half(d_y_fused), batch, cu::kRmsNormEps, tile, nullptr);
    cu::ref::rmsnorm_w4_gemm(matrix, as_half(d_x), as_half(d_nw), as_half(d_y_fused_ref), batch, cu::kRmsNormEps, nullptr);
    sync_device();

    std::vector<float> normalised = reference_rmsnorm(x, norm_weight, batch, shape.cols, cu::kRmsNormEps);
    for (float& v : normalised) {
        v = round_to_half(v);  // the GEMM consumes FP16 activations
    }
    const std::vector<float> reference = reference_gemm(dequantized, normalised, shape.rows, shape.cols, batch);
    const std::vector<float> y_separate = download_half(d_y_separate, d_y_separate.size());
    const std::vector<float> y_fused = download_half(d_y_fused, d_y_fused.size());
    const std::vector<float> y_fused_ref = download_half(d_y_fused_ref, d_y_fused_ref.size());
    const std::string suffix = "_B" + std::to_string(batch) + "_" + shape_name(shape) + (tile == 0 ? "" : "_rpw" + std::to_string(tile));
    report.record_rel("rmsnorm_gemm_separate" + suffix, compare(y_separate, reference), 2e-3);
    report.record_rel("rmsnorm_gemm_fused" + suffix, compare(y_fused, reference), 2e-3);
    report.record_rel("rmsnorm_gemm_fused_vs_separate" + suffix, compare(y_fused, y_separate), 1e-3);
    report.record_rel("rmsnorm_gemm_fused_vs_ref" + suffix, compare(y_fused, y_fused_ref), kNewVsRefRelTol);
}

void run_geglu_case(ParityReport& report, Rng& rng, int rows, int n) {
    const std::vector<float> gate = random_half_values(static_cast<size_t>(rows) * n, 2.0f, rng);
    const std::vector<float> up = random_half_values(static_cast<size_t>(rows) * n, 1.0f, rng);
    DeviceBuffer<uint16_t> d_gate(gate.size());
    DeviceBuffer<uint16_t> d_up(up.size());
    DeviceBuffer<uint16_t> d_out(gate.size());
    d_gate.upload(to_half_bits(gate));
    d_up.upload(to_half_bits(up));
    cu::geglu(as_half(d_gate), as_half(d_up), as_half(d_out), rows, n, nullptr, nullptr);
    sync_device();
    std::vector<float> reference(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) {
        reference[i] = static_cast<float>(reference_gelu_tanh(gate[i]) * static_cast<double>(up[i]));
    }
    report.record_rel("geglu_" + std::to_string(rows) + "x" + std::to_string(n),
                      compare(download_half(d_out, gate.size()), reference), 1e-3);
}


// ---------------------------------------------------------------------------
// Flash decode parity. Two kinds of CPU references:
//   * TieredKVCache::attend_reference (cold INT4 pages + hot + tree), and
//   * a direct double-precision attention over FP16 tokens (hot / tree only) for the edge cases that the
//     cache class cannot express: ring-wrapped sliding windows, all-masked rows, many nodes, empty chunks.
// Every case also runs the reference kernel (ref::flash_decode, 8aba759 split heuristic) and compares the
// optimised kernel against it for every chunk variant.
// ---------------------------------------------------------------------------
constexpr int kTreeNodes = 4;
constexpr uint16_t kTreeMasks[kTreeNodes] = {0b0001, 0b0011, 0b0101, 0b1011};  // node 1, 2 are siblings
constexpr uint8_t kTreeDepths[kTreeNodes] = {0, 1, 1, 2};
constexpr double kFlashAbsTol = 2e-3;
constexpr double kFlashRelTol = 2e-3;
constexpr double kFlashNewVsRefRelTol = 1e-3;

// Device-side inputs of one flash case.
struct FlashInputs {
    DeviceBuffer<uint8_t> cold;
    DeviceBuffer<uint16_t> hot;
    DeviceBuffer<uint16_t> tree;
    DeviceBuffer<uint16_t> q;
    DeviceBuffer<uint16_t> masks;
    cu::TieredKVView view{};
    int nodes = 0;
    int n_kv = 1;
    float scale = 1.0f;
};

bool flash_ok(const ErrorStats& stats, double rel_tol) {
    return std::isfinite(stats.max_abs) && stats.max_abs < kFlashAbsTol && std::isfinite(stats.rel_rms) &&
           stats.rel_rms < rel_tol;
}

// Runs the reference kernel and the optimised kernel (every chunk variant + the production heuristic) on `in`
// and compares them with `reference` (CPU) and with each other. Also checks the graph-replay `valid_nodes` path.
void check_flash(ParityReport& report, const DeviceInfo& device, const std::string& label, FlashInputs& in,
                 const std::vector<float>& reference, std::vector<int> chunk_variants) {
    const int n_keys = cu::flash_decode_key_count(in.view);
    const size_t out_count = static_cast<size_t>(in.nodes) * cu::kQHeads * cu::kHeadDim;
    DeviceBuffer<uint16_t> d_out(out_count);

    // ---- reference kernel (its own split heuristic and workspace) ----
    const int ref_chunk = cu::ref::flash_decode_choose_chunk_keys(n_keys, in.nodes, in.n_kv, device.sm_count);
    const size_t ref_workspace_bytes =
        cu::flash_decode_workspace_bytes(in.nodes, cu::flash_decode_num_chunks(n_keys, ref_chunk));
    DeviceBuffer<unsigned char> d_ref_workspace(ref_workspace_bytes);
    d_out.zero();
    cu::ref::flash_decode(in.view, as_half(in.q), in.masks.get(), in.nodes, in.scale, ref_chunk, d_ref_workspace.get(),
                          ref_workspace_bytes, as_half(d_out), nullptr, nullptr);
    sync_device();
    const std::vector<float> y_ref = download_half(d_out, out_count);
    report.record(label + "_refkernel", compare(y_ref, reference), flash_ok(compare(y_ref, reference), kFlashRelTol));

    // ---- optimised kernel ----
    const int chosen_chunk = cu::flash_decode_choose_chunk_keys(n_keys, in.nodes, in.n_kv, device.sm_count);
    if (std::find(chunk_variants.begin(), chunk_variants.end(), chosen_chunk) == chunk_variants.end()) {
        chunk_variants.push_back(chosen_chunk);  // the production heuristic is always covered, once
    }
    size_t workspace_bytes = 0;
    for (int chunk : chunk_variants) {
        workspace_bytes = std::max(
            workspace_bytes, cu::flash_decode_workspace_bytes(in.nodes, cu::flash_decode_num_chunks(n_keys, chunk)));
    }
    DeviceBuffer<unsigned char> d_workspace(workspace_bytes);
    for (int chunk : chunk_variants) {
        d_out.zero();
        cu::flash_decode(in.view, as_half(in.q), in.masks.get(), in.nodes, in.scale, chunk, d_workspace.get(),
                         workspace_bytes, as_half(d_out), nullptr, nullptr);
        sync_device();
        const std::vector<float> y = download_half(d_out, out_count);
        const std::string name = label + "_chunk" + std::to_string(chunk);
        const ErrorStats vs_cpu = compare(y, reference);
        const ErrorStats vs_ref = compare(y, y_ref);
        report.record(name, vs_cpu, flash_ok(vs_cpu, kFlashRelTol));
        report.record(name + "_vs_ref", vs_ref, flash_ok(vs_ref, kFlashNewVsRefRelTol));
    }

    // Graph-replay path: nodes >= *valid_nodes must be skipped (output untouched), the others exact.
    if (in.nodes >= 2) {
        const int valid = std::max(1, in.nodes / 2);
        DeviceBuffer<int> d_valid(1);
        d_valid.upload(std::vector<int>{valid});
        d_out.zero();
        cu::flash_decode(in.view, as_half(in.q), in.masks.get(), in.nodes, in.scale, chunk_variants.front(),
                         d_workspace.get(), workspace_bytes, as_half(d_out), d_valid.get(), nullptr);
        sync_device();
        const std::vector<float> partial_out = download_half(d_out, out_count);
        const size_t live = static_cast<size_t>(valid) * cu::kQHeads * cu::kHeadDim;
        const ErrorStats live_stats = compare(std::vector<float>(partial_out.begin(), partial_out.begin() + live),
                                              std::vector<float>(reference.begin(), reference.begin() + live));
        bool skipped_untouched = true;
        for (size_t i = live; i < partial_out.size(); ++i) {
            skipped_untouched = skipped_untouched && partial_out[i] == 0.0f;
        }
        report.record(label + "_valid_nodes" + std::to_string(valid), live_stats,
                      skipped_untouched && flash_ok(live_stats, kFlashRelTol));
    }
}

void run_flash_case(ParityReport& report, const DeviceInfo& device, Rng& rng, const std::string& label, int n_kv,
                    int ctx, const std::vector<int>& chunk_variants) {
    qloth::v2::TieredKVConfig config;
    config.n_kv_heads = n_kv;
    qloth::v2::TieredKVCache cache(config);

    // Keep FP16 copies of every appended token (the cache does not expose its tiers).
    std::vector<uint16_t> token_bits(static_cast<size_t>(ctx) * n_kv * cu::kKVStride);
    std::vector<float> v(static_cast<size_t>(n_kv) * cu::kHeadDim);
    std::vector<float> kr(static_cast<size_t>(n_kv) * cu::kKRDim);
    auto fill_token = [&](uint16_t* bits_out) {
        for (float& value : v) {
            value = 0.5f * rng.normal();
        }
        for (float& value : kr) {
            value = 0.5f * rng.normal();
        }
        for (int h = 0; h < n_kv; ++h) {
            for (int i = 0; i < cu::kKVStride; ++i) {
                const float value = i < cu::kHeadDim ? v[h * cu::kHeadDim + i] : kr[h * cu::kKRDim + i - cu::kHeadDim];
                bits_out[h * cu::kKVStride + i] = qloth::v2::f32_to_f16(value);
            }
        }
    };
    for (int t = 0; t < ctx; ++t) {
        fill_token(&token_bits[static_cast<size_t>(t) * n_kv * cu::kKVStride]);
        cache.append(v.data(), kr.data());
    }
    std::vector<uint16_t> tree_bits(static_cast<size_t>(kTreeNodes) * n_kv * cu::kKVStride);
    for (int node = 0; node < kTreeNodes; ++node) {
        fill_token(&tree_bits[static_cast<size_t>(node) * n_kv * cu::kKVStride]);
        cache.append_tree(v.data(), kr.data());
    }

    const int cold_pages = static_cast<int>(cache.cold_pages());
    const int hot_tokens = ctx - cold_pages * cu::kPageTokens;
    std::vector<uint8_t> cold_host(static_cast<size_t>(n_kv) * std::max(cold_pages, 1) * cu::kKVPageBytes);
    for (int h = 0; h < n_kv; ++h) {
        for (int p = 0; p < cold_pages; ++p) {
            const std::vector<uint8_t>& page = cache.cold_page(static_cast<size_t>(p), static_cast<size_t>(h));
            std::memcpy(&cold_host[(static_cast<size_t>(h) * cold_pages + p) * cu::kKVPageBytes], page.data(),
                        cu::kKVPageBytes);
        }
    }
    std::vector<uint16_t> hot_host(static_cast<size_t>(n_kv) * std::max(hot_tokens, 1) * cu::kKVStride);
    for (int h = 0; h < n_kv; ++h) {
        for (int i = 0; i < hot_tokens; ++i) {
            const size_t token = static_cast<size_t>(cold_pages) * cu::kPageTokens + i;
            std::memcpy(&hot_host[(static_cast<size_t>(h) * hot_tokens + i) * cu::kKVStride],
                        &token_bits[(token * n_kv + h) * cu::kKVStride], cu::kKVStride * sizeof(uint16_t));
        }
    }
    std::vector<uint16_t> tree_host(static_cast<size_t>(n_kv) * cu::kMaxTreeNodes * cu::kKVStride, 0);
    for (int h = 0; h < n_kv; ++h) {
        for (int node = 0; node < kTreeNodes; ++node) {
            std::memcpy(&tree_host[(static_cast<size_t>(h) * cu::kMaxTreeNodes + node) * cu::kKVStride],
                        &tree_bits[(static_cast<size_t>(node) * n_kv + h) * cu::kKVStride],
                        cu::kKVStride * sizeof(uint16_t));
        }
    }

    // sigma_q = 0.25 -> score std ~2.8: peaky softmax, so max-rescaling and chunk merging are really exercised.
    const std::vector<float> q = random_half_values(static_cast<size_t>(kTreeNodes) * cu::kQHeads * cu::kHeadDim, 0.25f, rng);
    std::vector<float> reference(q.size());
    cache.attend_reference(q.data(), kTreeNodes, kTreeMasks, kTreeDepths, reference.data());

    FlashInputs in;
    in.cold.allocate(cold_host.size());
    in.hot.allocate(hot_host.size());
    in.tree.allocate(tree_host.size());
    in.q.allocate(q.size());
    in.masks.allocate(kTreeNodes);
    in.cold.upload(cold_host);
    in.hot.upload(hot_host);
    in.tree.upload(tree_host);
    in.q.upload(to_half_bits(q));
    in.masks.upload(kTreeMasks, kTreeNodes);
    in.view.cold = in.cold.get();
    in.view.hot = as_half(in.hot);
    in.view.tree = as_half(in.tree);
    in.view.n_kv_heads = n_kv;
    in.view.cold_pages = cold_pages;
    in.view.cold_stride_pages = std::max(cold_pages, 1);
    in.view.hot_tokens = hot_tokens;
    in.view.hot_stride_tokens = std::max(hot_tokens, 1);
    in.view.tree_slots = kTreeNodes;
    in.nodes = kTreeNodes;
    in.n_kv = n_kv;
    in.scale = qloth::v2::TieredKVConfig{}.attn_scale;
    check_flash(report, device, label + "_ctx" + std::to_string(ctx), in, reference, chunk_variants);
}

// ---- FP16-only edge cases with a direct double-precision reference ----------------------------------------
struct Fp16FlashSpec {
    std::string label;
    int n_kv = 1;
    int hot_tokens = 0;    // public keys (all FP16, no cold pages)
    int ring_start = -1;   // >= 0: the hot buffer is a ring whose oldest token sits at physical slot ring_start
    int tree_slots = 0;
    std::vector<uint16_t> masks;  // one per node (nodes = masks.size()); bit j = tree slot j visible
    std::vector<int> chunks;
};

// out[node][head][i] = sum_k softmax_k(scale * q . K_k) V_k[i]; K_k is [V | K_R] with the proportional-RoPE
// coordinate swap of the cache class, V_k[i] = x[i]. Rows without any visible key are zero.
std::vector<float> reference_attention_fp16(const std::vector<uint16_t>& public_tokens, int n_public,
                                            const std::vector<uint16_t>& tree_tokens, int n_kv,
                                            const std::vector<float>& q, const std::vector<uint16_t>& masks,
                                            int tree_slots, float scale) {
    const int nodes = static_cast<int>(masks.size());
    std::vector<float> out(static_cast<size_t>(nodes) * cu::kQHeads * cu::kHeadDim, 0.0f);
    const int group = cu::kQHeads / n_kv;
    auto token_f = [&](const std::vector<uint16_t>& tokens, int index, int kv, int i) {
        return static_cast<double>(f16_to_f32(tokens[(static_cast<size_t>(index) * n_kv + kv) * cu::kKVStride + i]));
    };
    for (int node = 0; node < nodes; ++node) {
        for (int h = 0; h < cu::kQHeads; ++h) {
            const int kv = h / group;
            const float* qh = &q[(static_cast<size_t>(node) * cu::kQHeads + h) * cu::kHeadDim];
            std::vector<const std::vector<uint16_t>*> sources;
            std::vector<int> indices;
            for (int t = 0; t < n_public; ++t) {
                sources.push_back(&public_tokens);
                indices.push_back(t);
            }
            for (int s = 0; s < tree_slots; ++s) {
                if ((masks[node] >> s) & 1u) {
                    sources.push_back(&tree_tokens);
                    indices.push_back(s);
                }
            }
            if (sources.empty()) {
                continue;
            }
            std::vector<double> score(sources.size());
            double max_score = -INFINITY;
            for (size_t k = 0; k < sources.size(); ++k) {
                double s = 0.0;
                for (int i = 0; i < cu::kHeadDim; ++i) {
                    const int j = i < cu::kRotSpan ? cu::kHeadDim + i
                                  : (i >= cu::kRotOffset2 && i < cu::kRotOffset2 + cu::kRotSpan
                                         ? cu::kHeadDim + cu::kRotSpan + i - cu::kRotOffset2
                                         : i);
                    s += static_cast<double>(qh[i]) * token_f(*sources[k], indices[k], kv, j);
                }
                score[k] = s * scale;
                max_score = std::max(max_score, score[k]);
            }
            double sum = 0.0;
            std::vector<double> acc(cu::kHeadDim, 0.0);
            for (size_t k = 0; k < sources.size(); ++k) {
                const double w = std::exp(score[k] - max_score);
                sum += w;
                for (int i = 0; i < cu::kHeadDim; ++i) {
                    acc[i] += w * token_f(*sources[k], indices[k], kv, i);
                }
            }
            for (int i = 0; i < cu::kHeadDim; ++i) {
                out[(static_cast<size_t>(node) * cu::kQHeads + h) * cu::kHeadDim + i] = static_cast<float>(acc[i] / sum);
            }
        }
    }
    return out;
}

void run_flash_fp16_case(ParityReport& report, const DeviceInfo& device, Rng& rng, const Fp16FlashSpec& spec) {
    const int n_kv = spec.n_kv;
    const int nodes = static_cast<int>(spec.masks.size());
    auto random_tokens = [&](int count) {
        std::vector<uint16_t> tokens(static_cast<size_t>(std::max(count, 1)) * n_kv * cu::kKVStride, 0);
        for (size_t i = 0; i < static_cast<size_t>(count) * n_kv * cu::kKVStride; ++i) {
            tokens[i] = qloth::v2::f32_to_f16(0.5f * rng.normal());
        }
        return tokens;
    };
    const std::vector<uint16_t> chrono = random_tokens(spec.hot_tokens);  // oldest -> newest
    const std::vector<uint16_t> tree_tokens = random_tokens(spec.tree_slots);
    const std::vector<float> q = random_half_values(static_cast<size_t>(nodes) * cu::kQHeads * cu::kHeadDim, 0.25f, rng);
    const std::vector<float> reference =
        reference_attention_fp16(chrono, spec.hot_tokens, tree_tokens, n_kv, q, spec.masks, spec.tree_slots, 1.0f);

    // Physical layout [kv][slot][640]: a ring starts at `ring_start`, i.e. chronological token i lives in
    // physical slot (ring_start + i) % N. The kernel has no ring concept: softmax is order independent, so it
    // must reproduce the chronological reference from the wrapped storage.
    const int hot_slots = std::max(spec.hot_tokens, 1);
    std::vector<uint16_t> hot_host(static_cast<size_t>(n_kv) * hot_slots * cu::kKVStride, 0);
    for (int i = 0; i < spec.hot_tokens; ++i) {
        const int slot = spec.ring_start >= 0 ? (spec.ring_start + i) % spec.hot_tokens : i;
        for (int h = 0; h < n_kv; ++h) {
            std::memcpy(&hot_host[(static_cast<size_t>(h) * hot_slots + slot) * cu::kKVStride],
                        &chrono[(static_cast<size_t>(i) * n_kv + h) * cu::kKVStride], cu::kKVStride * sizeof(uint16_t));
        }
    }
    std::vector<uint16_t> tree_host(static_cast<size_t>(n_kv) * cu::kMaxTreeNodes * cu::kKVStride, 0);
    for (int s = 0; s < spec.tree_slots; ++s) {
        for (int h = 0; h < n_kv; ++h) {
            std::memcpy(&tree_host[(static_cast<size_t>(h) * cu::kMaxTreeNodes + s) * cu::kKVStride],
                        &tree_tokens[(static_cast<size_t>(s) * n_kv + h) * cu::kKVStride],
                        cu::kKVStride * sizeof(uint16_t));
        }
    }

    FlashInputs in;
    in.cold.allocate(1);
    in.hot.allocate(hot_host.size());
    in.tree.allocate(tree_host.size());
    in.q.allocate(q.size());
    in.masks.allocate(spec.masks.size());
    in.hot.upload(hot_host);
    in.tree.upload(tree_host);
    in.q.upload(to_half_bits(q));
    in.masks.upload(spec.masks);
    in.view.cold = nullptr;
    in.view.hot = spec.hot_tokens > 0 ? as_half(in.hot) : nullptr;
    in.view.tree = spec.tree_slots > 0 ? as_half(in.tree) : nullptr;
    in.view.n_kv_heads = n_kv;
    in.view.cold_pages = 0;
    in.view.cold_stride_pages = 0;
    in.view.hot_tokens = spec.hot_tokens;
    in.view.hot_stride_tokens = hot_slots;
    in.view.tree_slots = spec.tree_slots;
    in.nodes = nodes;
    in.n_kv = n_kv;
    check_flash(report, device, spec.label, in, reference, spec.chunks);
}

std::vector<uint16_t> chain_masks(int nodes) {
    std::vector<uint16_t> masks(nodes);
    for (int n = 0; n < nodes; ++n) {
        masks[n] = static_cast<uint16_t>((1u << (n + 1)) - 1u);  // ancestors-or-self of a chain
    }
    return masks;
}

void run_flash_parity(ParityReport& report, const DeviceInfo& device, Rng& rng, bool quick) {
    // GQA16 (12B): 4 cold pages + 276 hot + 4 tree. GQA8 (26B): 7 cold pages + 308 hot.
    run_flash_case(report, device, rng, "flash_decode_gqa16", 1, 1300, quick ? std::vector<int>{64} : std::vector<int>{64, 224, 4096});
    run_flash_case(report, device, rng, "flash_decode_gqa8", 2, 2100, quick ? std::vector<int>{128} : std::vector<int>{32, 128, 4096});
    // 1311 public keys: with 32-key chunks the last chunk holds tree slots 1..3 only, which node 0 cannot see
    // (empty chunk -> m = -inf must merge without NaN).
    run_flash_case(report, device, rng, "flash_decode_gqa16_emptychunk", 1, 1311, {32});

    // Ring-wrapped sliding window: a full 1024-slot ring whose oldest token sits mid-buffer (GQA16 and GQA8).
    run_flash_fp16_case(report, device, rng, {"flash_ring_gqa16", 1, 1024, 357, 3, chain_masks(3), {128}});
    run_flash_fp16_case(report, device, rng, {"flash_ring_gqa8", 2, 480, 101, 2, chain_masks(2), {64}});
    // All-masked rows: no public key at all and nodes whose mask selects nothing -> zeros (no NaN), node 1 sees
    // exactly slot 1, node 3 sees slots {0, 2, 3}.
    run_flash_fp16_case(report, device, rng, {"flash_allmasked_gqa16", 1, 0, -1, 4, {0b0000, 0b0010, 0b0000, 0b1101}, {32, 64}});
    run_flash_fp16_case(report, device, rng, {"flash_allmasked_gqa8", 2, 0, -1, 3, {0b000, 0b100, 0b000}, {32}});
    // Empty tree chunk with public keys: 1280 public keys (multiple of 32), 16 tree slots; nodes with mask 0
    // leave the trailing tree-only chunk empty (m = -inf, l = 0) while the node with mask 0xFFFF fills it.
    run_flash_fp16_case(report, device, rng, {"flash_emptytree_gqa16", 1, 1280, -1, 16, {0x0000, 0x0001, 0xFFFF, 0x0000}, {32, 96}});
    // Many nodes (B = 16): the node loop inside the CTA, chain tree, partially visible tree tiles.
    run_flash_fp16_case(report, device, rng, {"flash_nodes16_gqa16", 1, 224, -1, 16, chain_masks(16), {64, 160}});
    if (!quick) {
        run_flash_fp16_case(report, device, rng, {"flash_nodes16_gqa8", 2, 160, -1, 16, chain_masks(16), {96}});
        run_flash_fp16_case(report, device, rng, {"flash_ring_gqa16_b16", 1, 1024, 1000, 16, chain_masks(16), {256, 512}});
    }
}

// ---------------------------------------------------------------------------
// Softcap + argmax parity (262,144-way row).
// ---------------------------------------------------------------------------
void run_softcap_argmax_parity(ParityReport& report, Rng& rng) {
    constexpr int kVocab = 262144;
    std::vector<float> logits = gaussian(kVocab, 8.0f, rng);
    // Two identical maxima: the lowest index must win; the second one sits in a late block.
    logits[17] = 100.0f;
    logits[200003] = 100.0f;

    DeviceBuffer<float> d_logits(kVocab);
    DeviceBuffer<float> d_capped(kVocab);
    DeviceBuffer<int> d_index(1);
    DeviceBuffer<unsigned char> d_workspace(cu::argmax_workspace_bytes());
    d_logits.upload(logits);

    cu::softcap(d_logits.get(), d_capped.get(), kVocab, nullptr);
    cu::argmax(d_capped.get(), kVocab, d_index.get(), d_workspace.get(), nullptr);
    sync_device();

    std::vector<float> expected(kVocab);
    int expected_index = 0;
    for (int i = 0; i < kVocab; ++i) {
        expected[i] = static_cast<float>(30.0 * std::tanh(static_cast<double>(logits[i]) / 30.0));
        if (expected[i] > expected[expected_index]) {
            expected_index = i;
        }
    }
    const ErrorStats softcap_stats = compare(d_capped.download(), expected);
    report.record("softcap_262144", softcap_stats, softcap_stats.max_abs < 1e-4);

    const int got = d_index.download(1)[0];
    ErrorStats index_stats;
    index_stats.max_abs = got == expected_index ? 0.0 : 1.0;
    report.record("argmax_tie_lowest_262144", index_stats, got == expected_index && got == 17);

    // Random row without ties, maximum placed in the last block's tail.
    std::vector<float> random_row = gaussian(kVocab, 4.0f, rng);
    random_row[kVocab - 3] = 77.0f;
    d_logits.upload(random_row);
    cu::argmax(d_logits.get(), kVocab, d_index.get(), d_workspace.get(), nullptr);
    sync_device();
    const int got_random = d_index.download(1)[0];
    const int want_random = static_cast<int>(std::max_element(random_row.begin(), random_row.end()) - random_row.begin());
    ErrorStats random_stats;
    random_stats.max_abs = got_random == want_random ? 0.0 : 1.0;
    report.record("argmax_random_262144", random_stats, got_random == want_random);
}

// ---------------------------------------------------------------------------
// CUDA-graph replay parity: capture [rmsnorm -> gemv -> probe] | DMA boundary | [geglu].
// ---------------------------------------------------------------------------
// Folds the per-bucket device tables into per-node integers so replays prove that the kernels
// really read masks / depths / expert slots / valid_count from device memory.
__global__ void probe_tables_kernel(const uint16_t* masks, const int* depths, const int* expert_slots,
                                    const int* valid_count, int* out) {
    const int node = static_cast<int>(threadIdx.x);
    if (node < *valid_count) {
        int folded = static_cast<int>(masks[node]) * 31 + depths[node] * 7;
        for (int k = 0; k < cu::kGraphExpertsPerNode; ++k) {
            folded += expert_slots[node * cu::kGraphExpertsPerNode + k] * (k + 1);
        }
        out[node] = folded;
    }
}

struct GraphStepBuffers {
    static constexpr int kBatch = 4;
    static constexpr int kRows = 96;
    static constexpr int kCols = 704;
    static constexpr int kGroup = 128;

    DeviceBuffer<uint8_t> weights;
    DeviceBuffer<uint16_t> norm_weight;
    DeviceBuffer<uint16_t> x;
    DeviceBuffer<uint16_t> xn;
    DeviceBuffer<uint16_t> projected;
    DeviceBuffer<uint16_t> up;
    DeviceBuffer<uint16_t> out;
    DeviceBuffer<int> probe;
    cu::W4Matrix matrix{};

    void reset_outputs(cudaStream_t stream) {
        QLOTH_CUDA_CHECK(cudaMemsetAsync(xn.get(), 0, xn.size() * sizeof(uint16_t), stream));
        QLOTH_CUDA_CHECK(cudaMemsetAsync(projected.get(), 0, projected.size() * sizeof(uint16_t), stream));
        QLOTH_CUDA_CHECK(cudaMemsetAsync(out.get(), 0, out.size() * sizeof(uint16_t), stream));
        QLOTH_CUDA_CHECK(cudaMemsetAsync(probe.get(), 0, probe.size() * sizeof(int), stream));
    }

    // Segment 0: everything before the boundary (rows >= valid_count are skipped via device memory).
    void segment0(const cu::GraphBucket& bucket, cudaStream_t stream) {
        cu::rmsnorm(as_half(x), as_half(norm_weight), as_half(xn), kBatch, kCols, cu::kRmsNormEps, bucket.valid_count,
                    stream);
        cu::w4_gemm(matrix, as_half(xn), as_half(projected), kBatch, stream);
        QLOTH_LAUNCH(probe_tables_kernel, dim3(1), dim3(cu::kGraphMaxNodes), 0, stream)(
            bucket.masks, bucket.depths, bucket.expert_slots, bucket.valid_count, probe.get());
        QLOTH_CUDA_CHECK(cudaGetLastError());
    }

    // Segment 1: consumes the uploaded `up` slice.
    void segment1(const cu::GraphBucket& bucket, cudaStream_t stream) {
        cu::geglu(as_half(projected), as_half(up), as_half(out), kBatch, kRows, bucket.valid_count, stream);
    }
};

struct GraphSnapshot {
    std::vector<uint16_t> xn;
    std::vector<uint16_t> projected;
    std::vector<uint16_t> out;
    std::vector<int> probe;
};

GraphSnapshot snapshot(const GraphStepBuffers& buffers) {
    return {buffers.xn.download(), buffers.projected.download(), buffers.out.download(), buffers.probe.download()};
}

bool identical(const GraphSnapshot& a, const GraphSnapshot& b) {
    return a.xn == b.xn && a.projected == b.projected && a.out == b.out && a.probe == b.probe;
}

cu::GraphReplayPlan make_plan(int valid_count, uint16_t mask_seed, int slot_seed) {
    cu::GraphReplayPlan plan;
    plan.valid_count = valid_count;
    for (int i = 0; i < cu::kGraphMaxNodes; ++i) {
        plan.masks[i] = static_cast<uint16_t>((mask_seed << (i % 3)) | (1u << i));
        plan.depths[i] = (i * 3 + slot_seed) % 5;
        for (int k = 0; k < cu::kGraphExpertsPerNode; ++k) {
            plan.expert_slots[i * cu::kGraphExpertsPerNode + k] = (slot_seed + 7 * i + 13 * k) % 64;
        }
    }
    return plan;
}

void run_graph_parity(ParityReport& report, Rng& rng) {
    using Buffers = GraphStepBuffers;
    Buffers buffers;
    const std::vector<float> weights = gaussian(static_cast<size_t>(Buffers::kRows) * Buffers::kCols, 0.05f, rng);
    const std::vector<uint8_t> blob = pack_w4a16(weights, Buffers::kRows, Buffers::kCols, Buffers::kGroup);
    const std::vector<float> norm_weight = random_half_values(Buffers::kCols, 0.2f, rng);
    const std::vector<float> x = make_norm_input(static_cast<size_t>(Buffers::kBatch) * Buffers::kCols, rng);
    const size_t projected_count = static_cast<size_t>(Buffers::kBatch) * Buffers::kRows;
    buffers.weights.allocate(blob.size());
    buffers.norm_weight.allocate(norm_weight.size());
    buffers.x.allocate(x.size());
    buffers.xn.allocate(x.size());
    buffers.projected.allocate(projected_count);
    buffers.up.allocate(projected_count);
    buffers.out.allocate(projected_count);
    buffers.probe.allocate(cu::kGraphMaxNodes);
    buffers.weights.upload(blob);
    buffers.norm_weight.upload(to_half_bits(norm_weight));
    buffers.x.upload(to_half_bits(x));
    buffers.matrix = cu::w4_make_matrix(buffers.weights.get(), Buffers::kRows, Buffers::kCols, Buffers::kGroup);

    cu::SegmentedGraphRunner runner;
    runner.capture(Buffers::kBatch,
                   {[&buffers](const cu::GraphBucket& b, cudaStream_t s) { buffers.segment0(b, s); },
                    [&buffers](const cu::GraphBucket& b, cudaStream_t s) { buffers.segment1(b, s); }});
    const cu::GraphBucket& bucket = runner.bucket(Buffers::kBatch);

    cudaStream_t eager_stream = nullptr;
    QLOTH_CUDA_CHECK(cudaStreamCreate(&eager_stream));

    struct Replay {
        const char* label;
        cu::GraphReplayPlan plan;
        std::vector<uint16_t> host_up;  // data delivered by the boundary
        bool cpu_fallback;
    };
    std::vector<Replay> replays;
    replays.push_back({"graph_replay_dma_valid4", make_plan(4, 0x0005, 3), to_half_bits(random_half_values(projected_count, 1.0f, rng)), false});
    replays.push_back({"graph_replay_cpu_valid2", make_plan(2, 0x0011, 9), to_half_bits(random_half_values(projected_count, 2.0f, rng)), true});
    replays.push_back({"graph_replay_dma_valid1", make_plan(1, 0x0003, 5), to_half_bits(random_half_values(projected_count, 0.5f, rng)), false});

    for (Replay& replay : replays) {
        const size_t bytes = replay.host_up.size() * sizeof(uint16_t);
        // --- graph path ---
        cu::GraphBoundary boundary;
        boundary.device_dst = buffers.up.get();
        boundary.bytes = bytes;
        if (replay.cpu_fallback) {
            boundary.kind = cu::GraphBoundary::Kind::kCpuFallback;
            const std::vector<uint16_t>* source = &replay.host_up;
            boundary.cpu_fn = [source](void* pinned, size_t count) { std::memcpy(pinned, source->data(), count); };
        } else {
            boundary.kind = cu::GraphBoundary::Kind::kDma;
            boundary.host_src = replay.host_up.data();
        }
        replay.plan.boundaries = {boundary};
        buffers.reset_outputs(runner.compute_stream());
        QLOTH_CUDA_CHECK(cudaMemsetAsync(buffers.up.get(), 0, bytes, runner.compute_stream()));
        runner.replay(Buffers::kBatch, replay.plan);
        runner.synchronize();
        const GraphSnapshot graph_result = snapshot(buffers);

        // --- eager path: same segment functions, plain launches, synchronous uploads ---
        cu::DeviceTables tables{};
        std::memcpy(tables.masks, replay.plan.masks.data(), sizeof(tables.masks));
        std::memcpy(tables.depths, replay.plan.depths.data(), sizeof(tables.depths));
        std::memcpy(tables.expert_slots, replay.plan.expert_slots.data(), sizeof(tables.expert_slots));
        tables.valid_count = replay.plan.valid_count;
        QLOTH_CUDA_CHECK(cudaMemcpy(bucket.tables, &tables, sizeof(tables), cudaMemcpyHostToDevice));
        buffers.reset_outputs(eager_stream);
        QLOTH_CUDA_CHECK(cudaStreamSynchronize(eager_stream));
        buffers.segment0(bucket, eager_stream);
        QLOTH_CUDA_CHECK(cudaStreamSynchronize(eager_stream));
        QLOTH_CUDA_CHECK(cudaMemcpy(buffers.up.get(), replay.host_up.data(), bytes, cudaMemcpyHostToDevice));
        buffers.segment1(bucket, eager_stream);
        QLOTH_CUDA_CHECK(cudaStreamSynchronize(eager_stream));
        const GraphSnapshot eager_result = snapshot(buffers);

        const ErrorStats stats = compare(from_half_bits(graph_result.out), from_half_bits(eager_result.out));
        bool probe_nonzero = false;
        for (int i = 0; i < replay.plan.valid_count; ++i) {
            probe_nonzero = probe_nonzero || graph_result.probe[i] != 0;
        }
        report.record(replay.label, stats, identical(graph_result, eager_result) && probe_nonzero);
    }
    (void)cudaStreamDestroy(eager_stream);
}

// ---------------------------------------------------------------------------
// Roofline.
//
// JSON row keys (the first eight are the original schema, kept stable):
//   kernel, batch, rows, cols, group_size, us, gbps, pct_peak,
//   stage1_us, stage2_us (flash: split-K partial kernel / merge kernel timed on their own; 0 otherwise),
//   tflops (useful FP32-equivalent work: 2 * rows * cols * batch; flash: 4 * nodes * 16 * keys * 512),
//   nodes_per_s (batch rows resp. tree nodes completed per second), dram_bytes_est (weights/KV read once +
//   activations + outputs (+ split-K workspace write and re-read)), eff_gbps (= dram_bytes_est / us).
// gbps / pct_peak keep their original meaning: weight resp. KV bytes only.
// `*_ref` rows time the scalar reference kernels (8aba759) under identical conditions.
// ---------------------------------------------------------------------------
struct RooflineRow {
    std::string kernel;
    int batch = 0;
    int rows = 0;
    int cols = 0;
    int group_size = 0;
    double us = 0.0;
    double gbps = 0.0;
    double pct_peak = 0.0;
    double stage1_us = 0.0;
    double stage2_us = 0.0;
    double tflops = 0.0;
    double nodes_per_s = 0.0;
    double dram_bytes_est = 0.0;
    double eff_gbps = 0.0;
};

struct RooflineWork {
    double bytes = 0.0;       // weight / KV bytes read (-> gbps)
    double dram_bytes = 0.0;  // all estimated DRAM traffic (-> dram_bytes_est, eff_gbps)
    double flops = 0.0;
    double nodes = 0.0;       // batch rows / tree nodes per launch
    double stage1_us = 0.0;
    double stage2_us = 0.0;
};

class RooflineLog {
public:
    explicit RooflineLog(double peak_gbps) : peak_gbps_(peak_gbps) {}

    void add(const std::string& kernel, int batch, int rows, int cols, int group, double us, const RooflineWork& work) {
        RooflineRow row;
        row.kernel = kernel;
        row.batch = batch;
        row.rows = rows;
        row.cols = cols;
        row.group_size = group;
        row.us = us;
        row.gbps = work.bytes / (us * 1e-6) / 1e9;
        row.pct_peak = peak_gbps_ > 0.0 ? 100.0 * row.gbps / peak_gbps_ : 0.0;
        row.stage1_us = work.stage1_us;
        row.stage2_us = work.stage2_us;
        row.tflops = work.flops / (us * 1e-6) / 1e12;
        row.nodes_per_s = work.nodes / (us * 1e-6);
        row.dram_bytes_est = work.dram_bytes;
        row.eff_gbps = work.dram_bytes / (us * 1e-6) / 1e9;
        std::printf("ROOFLINE %-22s B=%-2d %6dx%-6d G%-3d %9.2f us %8.1f GB/s %5.1f%% of peak  eff %8.1f GB/s %7.3f TFLOP/s", kernel.c_str(),
                    batch, rows, cols, group, row.us, row.gbps, row.pct_peak, row.eff_gbps, row.tflops);
        if (row.stage1_us > 0.0 || row.stage2_us > 0.0) {
            std::printf("  stage1 %8.2f us stage2 %7.2f us", row.stage1_us, row.stage2_us);
        }
        std::printf("\n");
        std::fflush(stdout);
        rows_.push_back(row);
    }

    void write_json(const std::string& path) const {
        std::FILE* file = std::fopen(path.c_str(), "w");
        if (file == nullptr) {
            throw std::runtime_error("cannot open JSON output: " + path);
        }
        std::fprintf(file, "[\n");
        for (size_t i = 0; i < rows_.size(); ++i) {
            const RooflineRow& r = rows_[i];
            std::fprintf(file,
                         "  {\"kernel\": \"%s\", \"batch\": %d, \"rows\": %d, \"cols\": %d, \"group_size\": %d, "
                         "\"us\": %.4f, \"gbps\": %.4f, \"pct_peak\": %.4f, "
                         "\"stage1_us\": %.4f, \"stage2_us\": %.4f, \"tflops\": %.6f, \"nodes_per_s\": %.4f, "
                         "\"dram_bytes_est\": %.1f, \"eff_gbps\": %.4f}%s\n",
                         r.kernel.c_str(), r.batch, r.rows, r.cols, r.group_size, r.us, r.gbps, r.pct_peak, r.stage1_us,
                         r.stage2_us, r.tflops, r.nodes_per_s, r.dram_bytes_est, r.eff_gbps,
                         i + 1 < rows_.size() ? "," : "");
        }
        std::fprintf(file, "]\n");
        std::fclose(file);
    }

private:
    double peak_gbps_;
    std::vector<RooflineRow> rows_;
};

// Average microseconds per call of launch(i); warm-up first.
template <class Launch>
double time_us(Launch&& launch, int warmup, int iters) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    QLOTH_CUDA_CHECK(cudaEventCreate(&start));
    QLOTH_CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < warmup; ++i) {
        launch(i);
    }
    QLOTH_CUDA_CHECK(cudaEventRecord(start, nullptr));
    for (int i = 0; i < iters; ++i) {
        launch(i);
    }
    QLOTH_CUDA_CHECK(cudaEventRecord(stop, nullptr));
    QLOTH_CUDA_CHECK(cudaEventSynchronize(stop));
    float milliseconds = 0.0f;
    QLOTH_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);
    return static_cast<double>(milliseconds) * 1e3 / iters;
}

// Copies of a buffer so successive launches stream from DRAM instead of L2.
int rotation_copies(size_t bytes_per_copy, const DeviceInfo& device) {
    const size_t wanted = 3 * static_cast<size_t>(device.l2_bytes) / std::max<size_t>(bytes_per_copy, 1) + 1;
    const size_t memory_cap = (size_t{1} << 31) / std::max<size_t>(bytes_per_copy, 1);
    return static_cast<int>(std::clamp<size_t>(std::min(wanted, memory_cap), 1, 64));
}

// A syntactically valid W4A16 block with random nibbles (cols are multiples of 32 here).
std::vector<uint8_t> random_w4_block(int rows, int cols, int group, Rng& rng) {
    std::vector<uint8_t> blob(cu::w4_nbytes(rows, cols, group), 0);
    const size_t packed_bytes = static_cast<size_t>(rows) * cu::w4_padded_cols(cols, group) / 2;
    for (size_t i = 0; i < packed_bytes; i += 8) {
        const uint64_t word = rng.next_u64();
        std::memcpy(&blob[i], &word, std::min<size_t>(8, packed_bytes - i));
    }
    const size_t groups = cu::w4_padded_cols(cols, group) / group;
    const size_t scales_off = cu::w4_scales_offset(rows, cols, group);
    const size_t zeros_off = cu::w4_zeros_offset(rows, cols, group);
    for (size_t i = 0; i < static_cast<size_t>(rows) * groups; ++i) {
        store_u16_le(blob, scales_off + 2 * i, qloth::v2::f32_to_f16(0.004f + 0.004f * rng.uniform()));
        store_u16_le(blob, zeros_off + 2 * i, qloth::v2::f32_to_f16(-0.03f - 0.03f * rng.uniform()));
    }
    return blob;
}

void run_gemm_roofline(RooflineLog& log, const DeviceInfo& device, Rng& rng, const Options& options) {
    std::vector<Shape> shapes = {{3840, 3840, 128}, {15360, 3840, 128}, {3840, 15360, 128},   // 12B
                                 {704, 2816, 128},  {2816, 704, 128},   {2112, 2816, 128}, {2816, 2112, 128}};  // 26B
    std::vector<int> batches = {1, 4, 8, 16};
    if (options.quick) {
        shapes = {{3840, 3840, 128}, {704, 2816, 128}};
    }
    if (options.tiny) {
        shapes = {{64, 704, 128}};
        batches = {1, 4};
    }
    for (const Shape& shape : shapes) {
        const std::vector<uint8_t> blob = random_w4_block(shape.rows, shape.cols, shape.group, rng);
        const int copies = rotation_copies(blob.size(), device);
        std::vector<DeviceBuffer<uint8_t>> device_weights(copies);
        std::vector<cu::W4Matrix> matrices;
        for (DeviceBuffer<uint8_t>& buffer : device_weights) {
            buffer.allocate(blob.size());
            buffer.upload(blob);
            matrices.push_back(cu::w4_make_matrix(buffer.get(), shape.rows, shape.cols, shape.group));
        }
        for (int batch : batches) {
            const std::vector<float> x = random_half_values(static_cast<size_t>(batch) * shape.cols, 1.0f, rng);
            DeviceBuffer<uint16_t> d_x(x.size());
            DeviceBuffer<uint16_t> d_y(static_cast<size_t>(batch) * shape.rows);
            d_x.upload(to_half_bits(x));
            RooflineWork work;
            work.bytes = static_cast<double>(blob.size());
            work.dram_bytes = work.bytes + 2.0 * static_cast<double>(batch) * (shape.cols + shape.rows);
            work.flops = 2.0 * shape.rows * shape.cols * batch;
            work.nodes = batch;
            const int warmup = options.quick ? 1 : 10;
            const double us = time_us(
                [&](int i) { cu::w4_gemm(matrices[i % copies], as_half(d_x), as_half(d_y), batch, nullptr); }, warmup,
                options.iters);
            log.add(batch == 1 ? "w4_gemv" : "w4_gemm", batch, shape.rows, shape.cols, shape.group, us, work);
            const double us_ref = time_us(
                [&](int i) { cu::ref::w4_gemm(matrices[i % copies], as_half(d_x), as_half(d_y), batch, nullptr); },
                warmup, options.iters);
            log.add(batch == 1 ? "w4_gemv_ref" : "w4_gemm_ref", batch, shape.rows, shape.cols, shape.group, us_ref, work);
        }
    }
}

void run_flash_roofline(RooflineLog& log, const DeviceInfo& device, Rng& rng, const Options& options) {
    struct Case {
        int n_kv;
        int ctx;
    };
    std::vector<Case> cases = {{1, 4096}, {1, 32768}, {2, 4096}, {2, 32768}};
    if (options.tiny) {
        cases = {{1, 1024}};
    }
    std::vector<int> node_counts = options.quick ? std::vector<int>{1} : std::vector<int>{1, 4};
    if (options.tiny) {
        node_counts = {2};
    }
    constexpr int kHotTokens = 256;
    for (const Case& c : cases) {
        const int cold_pages = (c.ctx - kHotTokens) / cu::kPageTokens;
        const size_t cold_bytes = static_cast<size_t>(c.n_kv) * cold_pages * cu::kKVPageBytes;
        const size_t hot_halves = static_cast<size_t>(c.n_kv) * kHotTokens * cu::kKVStride;
        const size_t copy_bytes = cold_bytes + hot_halves * sizeof(uint16_t);

        // Random but valid cold pages (finite scales / zeros) and hot tokens.
        std::vector<uint8_t> cold_host(cold_bytes);
        for (size_t i = 0; i + 8 <= cold_host.size(); i += 8) {
            const uint64_t word = rng.next_u64();
            std::memcpy(&cold_host[i], &word, 8);
        }
        for (int h = 0; h < c.n_kv; ++h) {
            for (int p = 0; p < cold_pages; ++p) {
                const size_t page = (static_cast<size_t>(h) * cold_pages + p) * cu::kKVPageBytes;
                for (size_t i = 0; i < cu::kPageTokens * cu::kKVGroupsPerToken; ++i) {
                    store_u16_le(cold_host, page + cu::kColdNibbleBytes + 2 * i, qloth::v2::f32_to_f16(0.03f));
                    store_u16_le(cold_host, page + cu::kColdNibbleBytes + cu::kColdMetaBytes + 2 * i,
                                 qloth::v2::f32_to_f16(-0.2f));
                }
            }
        }
        std::vector<uint16_t> hot_host = to_half_bits(random_half_values(hot_halves, 0.5f, rng));
        const int copies = rotation_copies(copy_bytes, device);
        std::vector<DeviceBuffer<uint8_t>> d_cold(copies);
        std::vector<DeviceBuffer<uint16_t>> d_hot(copies);
        for (int i = 0; i < copies; ++i) {
            d_cold[i].allocate(cold_bytes);
            d_cold[i].upload(cold_host);
            d_hot[i].allocate(hot_halves);
            d_hot[i].upload(hot_host);
        }

        for (int nodes : node_counts) {
            DeviceBuffer<uint16_t> d_tree(static_cast<size_t>(c.n_kv) * cu::kMaxTreeNodes * cu::kKVStride);
            d_tree.zero();
            const std::vector<float> q = random_half_values(static_cast<size_t>(nodes) * cu::kQHeads * cu::kHeadDim, 0.1f, rng);
            DeviceBuffer<uint16_t> d_q(q.size());
            DeviceBuffer<uint16_t> d_out(q.size());
            d_q.upload(to_half_bits(q));
            std::vector<uint16_t> masks(nodes);
            for (int n = 0; n < nodes; ++n) {
                masks[n] = static_cast<uint16_t>((1u << (n + 1)) - 1u);  // chain tree
            }
            DeviceBuffer<uint16_t> d_masks(masks.size());
            d_masks.upload(masks);

            cu::TieredKVView view{};
            view.hot = nullptr;
            view.tree = as_half(d_tree);
            view.n_kv_heads = c.n_kv;
            view.cold_pages = cold_pages;
            view.cold_stride_pages = cold_pages;
            view.hot_tokens = kHotTokens;
            view.hot_stride_tokens = kHotTokens;
            view.tree_slots = nodes;
            const int n_keys = cu::flash_decode_key_count(view);
            const int warmup = options.quick ? 1 : 5;
            const int iters = options.quick ? std::max(1, options.iters / 4) : std::max(20, options.iters / 4);

            // KV bytes read once per kv head: cold 340 B/token, hot 1280 B/token.
            const double kv_bytes =
                static_cast<double>(c.n_kv) * (static_cast<double>(cold_pages) * cu::kPageTokens *
                                                   (cu::kColdTokenBytes + 2 * cu::kKVGroupsPerToken * 2) +
                                               static_cast<double>(kHotTokens) * cu::kKVStride * 2.0);
            const double qo_bytes = 2.0 * static_cast<double>(nodes) * cu::kQHeads * cu::kHeadDim * 2.0;  // q read + out write
            const double flops = 4.0 * nodes * cu::kQHeads * static_cast<double>(n_keys) * cu::kHeadDim;

            // Times one implementation (optimised or reference) end to end and per stage.
            auto measure = [&](const char* name, bool reference) {
                const int chunk = reference
                                      ? cu::ref::flash_decode_choose_chunk_keys(n_keys, nodes, c.n_kv, device.sm_count)
                                      : cu::flash_decode_choose_chunk_keys(n_keys, nodes, c.n_kv, device.sm_count);
                const int num_chunks = cu::flash_decode_num_chunks(n_keys, chunk);
                const size_t workspace_bytes = cu::flash_decode_workspace_bytes(nodes, num_chunks);
                DeviceBuffer<unsigned char> d_workspace(workspace_bytes);
                auto view_for = [&](int i) {
                    cu::TieredKVView v = view;
                    v.cold = d_cold[i % copies].get();
                    v.hot = as_half(d_hot[i % copies]);
                    return v;
                };
                auto run_total = [&](int i) {
                    if (reference) {
                        cu::ref::flash_decode(view_for(i), as_half(d_q), d_masks.get(), nodes, 1.0f, chunk,
                                              d_workspace.get(), workspace_bytes, as_half(d_out), nullptr, nullptr);
                    } else {
                        cu::flash_decode(view_for(i), as_half(d_q), d_masks.get(), nodes, 1.0f, chunk, d_workspace.get(),
                                         workspace_bytes, as_half(d_out), nullptr, nullptr);
                    }
                };
                auto run_stage1 = [&](int i) {
                    if (reference) {
                        cu::ref::flash_decode_partial(view_for(i), as_half(d_q), d_masks.get(), nodes, 1.0f, chunk,
                                                      d_workspace.get(), workspace_bytes, nullptr, nullptr);
                    } else {
                        cu::flash_decode_partial(view_for(i), as_half(d_q), d_masks.get(), nodes, 1.0f, chunk,
                                                 d_workspace.get(), workspace_bytes, nullptr, nullptr);
                    }
                };
                auto run_stage2 = [&](int) {
                    if (reference) {
                        cu::ref::flash_decode_merge(nodes, num_chunks, d_workspace.get(), as_half(d_out), nullptr, nullptr);
                    } else {
                        cu::flash_decode_merge(nodes, num_chunks, d_workspace.get(), as_half(d_out), nullptr, nullptr);
                    }
                };
                RooflineWork work;
                work.bytes = kv_bytes;
                // split-K workspace: acc + (m, l) written by stage 1, read back by stage 2.
                const double workspace_traffic =
                    2.0 * static_cast<double>(nodes) * cu::kQHeads * num_chunks * (cu::kHeadDim * 4.0 + 8.0);
                work.dram_bytes = kv_bytes + qo_bytes + workspace_traffic;
                work.flops = flops;
                work.nodes = nodes;
                const double us = time_us(run_total, warmup, iters);
                work.stage1_us = time_us(run_stage1, warmup, iters);  // stage 1 leaves a valid workspace for stage 2
                work.stage2_us = time_us(run_stage2, warmup, iters);
                log.add(name, nodes, c.ctx, cu::kHeadDim, cu::kKVGroup, us, work);
            };
            const char* name = c.n_kv == 1 ? "flash_decode_gqa16" : "flash_decode_gqa8";
            measure(name, false);
            measure(c.n_kv == 1 ? "flash_decode_gqa16_ref" : "flash_decode_gqa8_ref", true);
        }
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
void print_usage() {
    std::fprintf(stderr, "usage: qloth_v2_cuda_bench --mode parity|roofline|all [--json PATH] [--iters N] [--quick] [--tiny]\n");
}

bool parse_options(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
            options.mode = argv[++i];
        } else if (arg == "--json" && i + 1 < argc) {
            options.json_path = argv[++i];
        } else if (arg == "--iters" && i + 1 < argc) {
            options.iters = std::atoi(argv[++i]);
        } else if (arg == "--quick") {
            options.quick = true;
        } else if (arg == "--tiny") {
            options.tiny = true;
        } else {
            return false;
        }
    }
    return (options.mode == "parity" || options.mode == "roofline" || options.mode == "all") && options.iters > 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parse_options(argc, argv, options)) {
        print_usage();
        return 2;
    }
    try {
        const DeviceInfo device = query_device();
        std::printf("DEVICE %s sms=%d l2=%dMB peak=%.1fGB/s\n", device.name.c_str(), device.sm_count,
                    device.l2_bytes >> 20, device.peak_gbps);
        Rng rng(20261204);
        bool ok = true;

        if (options.mode == "parity" || options.mode == "all") {
            ParityReport report;
            run_gemm_parity(report, rng, options.quick);
            run_gemm_fuzz(report, options.quick);
            run_rmsnorm_case(report, rng, 4, 3840);
            run_rmsnorm_case(report, rng, 3, 100);
            run_fused_norm_case(report, rng, Shape{256, 3840, 128}, 4);
            run_fused_norm_case(report, rng, Shape{96, 2112, 64}, 16);
            run_fused_norm_case(report, rng, Shape{64, 704, 128}, 1);
            run_fused_norm_case(report, rng, Shape{40, 200, 64}, 8, 2);   // partial chunk + two rows per warp
            run_fused_norm_case(report, rng, Shape{64, 704, 128}, 4, 2);
            run_geglu_case(report, rng, 4, 2112);
            run_geglu_case(report, rng, 3, 100);
            run_flash_parity(report, device, rng, options.quick);
            run_softcap_argmax_parity(report, rng);
            run_graph_parity(report, rng);
            std::printf("PARITY_SUMMARY total=%d failed=%d\n", report.total(), report.failed());
            ok = report.all_passed();
        }
        if (options.mode == "roofline" || options.mode == "all") {
            RooflineLog log(device.peak_gbps);
            run_gemm_roofline(log, device, rng, options);
            run_flash_roofline(log, device, rng, options);
            if (!options.json_path.empty()) {
                log.write_json(options.json_path);
                std::printf("ROOFLINE_JSON %s\n", options.json_path.c_str());
            }
        }
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
}
