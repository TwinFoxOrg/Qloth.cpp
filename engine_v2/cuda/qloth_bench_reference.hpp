#pragma once
// Host-side helpers for qloth_v2_cuda_bench: deterministic RNG, the C1 W4A16 packer and
// reference decoder, CPU reference ops, error statistics and a tiny RAII device buffer.
// Everything here is plain C++20 (no device code).

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "qloth_kernels.cuh"
#include "qloth_tiered_kv.hpp"

namespace qloth::v2::bench {

using qloth::v2::f16_to_f32;
using qloth::v2::f32_to_f16;

// ---------------------------------------------------------------------------
// Deterministic RNG (xorshift64*) with Gaussian samples.
// ---------------------------------------------------------------------------
class Rng {
public:
    explicit Rng(uint64_t seed) : state_(seed * 2685821657736338717ULL + 0x9e3779b97f4a7c15ULL) {}

    uint64_t next_u64() {
        state_ ^= state_ >> 12;
        state_ ^= state_ << 25;
        state_ ^= state_ >> 27;
        return state_ * 2685821657736338717ULL;
    }

    float uniform() { return static_cast<float>((next_u64() >> 40) + 1) / 16777217.0f; }  // (0, 1)

    float normal() {
        const float u1 = uniform();
        const float u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
    }

private:
    uint64_t state_;
};

inline float round_to_half(float value) { return f16_to_f32(f32_to_f16(value)); }

// Gaussian values rounded through FP16 (what the device actually sees).
inline std::vector<float> random_half_values(size_t count, float stddev, Rng& rng) {
    std::vector<float> values(count);
    for (float& v : values) {
        v = round_to_half(stddev * rng.normal());
    }
    return values;
}

inline std::vector<uint16_t> to_half_bits(const std::vector<float>& values) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        bits[i] = f32_to_f16(values[i]);
    }
    return bits;
}

inline std::vector<float> from_half_bits(const std::vector<uint16_t>& bits) {
    std::vector<float> values(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) {
        values[i] = f16_to_f32(bits[i]);
    }
    return values;
}

// ---------------------------------------------------------------------------
// Error statistics.
// ---------------------------------------------------------------------------
struct ErrorStats {
    double max_abs = 0.0;
    double rel_rms = 0.0;
};

inline ErrorStats compare(const std::vector<float>& actual, const std::vector<float>& expected) {
    if (actual.size() != expected.size()) {
        throw std::invalid_argument("compare: size mismatch");
    }
    double sum_sq_diff = 0.0;
    double sum_sq_ref = 0.0;
    ErrorStats stats;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double diff = static_cast<double>(actual[i]) - static_cast<double>(expected[i]);
        if (!std::isfinite(diff)) {
            stats.max_abs = INFINITY;
            stats.rel_rms = INFINITY;
            return stats;
        }
        stats.max_abs = std::max(stats.max_abs, std::fabs(diff));
        sum_sq_diff += diff * diff;
        sum_sq_ref += static_cast<double>(expected[i]) * static_cast<double>(expected[i]);
    }
    stats.rel_rms = std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30));
    return stats;
}

// ---------------------------------------------------------------------------
// C1 W4A16 packer / reference decoder.
// ---------------------------------------------------------------------------
inline void store_u16_le(std::vector<uint8_t>& blob, size_t offset, uint16_t value) {
    blob[offset] = static_cast<uint8_t>(value & 0xffu);
    blob[offset + 1] = static_cast<uint8_t>(value >> 8);
}

inline uint16_t load_u16_le(const std::vector<uint8_t>& blob, size_t offset) {
    return static_cast<uint16_t>(blob[offset] | (static_cast<uint16_t>(blob[offset + 1]) << 8));
}

// Quantises w[rows][cols] with the C1 rule: per (row, group) zero = f16(min), scale = f16((max-min)/15),
// q = clip(rint((w - zero) / scale), 0, 15); constant group -> q = 0; tail nibbles are 0.
inline std::vector<uint8_t> pack_w4a16(const std::vector<float>& w, int rows, int cols, int group) {
    using cuda::w4_nbytes;
    const int padded = cuda::w4_padded_cols(cols, group);
    const int groups = padded / group;
    std::vector<uint8_t> blob(w4_nbytes(rows, cols, group), 0);
    const size_t scales_off = cuda::w4_scales_offset(rows, cols, group);
    const size_t zeros_off = cuda::w4_zeros_offset(rows, cols, group);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            const int c_begin = g * group;
            const int c_end = std::min(c_begin + group, cols);
            float lo = INFINITY;
            float hi = -INFINITY;
            for (int c = c_begin; c < c_end; ++c) {
                lo = std::min(lo, w[static_cast<size_t>(r) * cols + c]);
                hi = std::max(hi, w[static_cast<size_t>(r) * cols + c]);
            }
            const uint16_t zero_h = f32_to_f16(lo);
            const uint16_t scale_h = f32_to_f16((hi - lo) / 15.0f);
            const float zero = f16_to_f32(zero_h);
            const float scale = f16_to_f32(scale_h);
            store_u16_le(blob, scales_off + (static_cast<size_t>(r) * groups + g) * 2, scale_h);
            store_u16_le(blob, zeros_off + (static_cast<size_t>(r) * groups + g) * 2, zero_h);
            for (int c = c_begin; c < c_end; ++c) {
                int q = 0;
                if (scale != 0.0f) {
                    const float scaled = (w[static_cast<size_t>(r) * cols + c] - zero) / scale;
                    q = static_cast<int>(std::clamp(std::nearbyint(scaled), 0.0f, 15.0f));
                }
                const size_t byte = static_cast<size_t>(r) * padded / 2 + c / 2;
                blob[byte] = static_cast<uint8_t>(blob[byte] | (q << (4 * (c & 1))));
            }
        }
    }
    return blob;
}

// Decodes a C1 block back to floats[rows][cols] straight from the bytes (independent of the packer).
inline std::vector<float> dequantize_w4a16(const std::vector<uint8_t>& blob, int rows, int cols, int group) {
    const int padded = cuda::w4_padded_cols(cols, group);
    const int groups = padded / group;
    const size_t scales_off = cuda::w4_scales_offset(rows, cols, group);
    const size_t zeros_off = cuda::w4_zeros_offset(rows, cols, group);
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const uint8_t byte = blob[static_cast<size_t>(r) * padded / 2 + c / 2];
            const int q = (byte >> (4 * (c & 1))) & 15;
            const size_t meta = (static_cast<size_t>(r) * groups + c / group) * 2;
            const float scale = f16_to_f32(load_u16_le(blob, scales_off + meta));
            const float zero = f16_to_f32(load_u16_le(blob, zeros_off + meta));
            out[static_cast<size_t>(r) * cols + c] = static_cast<float>(q) * scale + zero;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// CPU reference ops (double accumulation).
// ---------------------------------------------------------------------------
// y[b][r] = sum_c w[r][c] * x[b][c], rounded to FP16 like the device output.
inline std::vector<float> reference_gemm(const std::vector<float>& w, const std::vector<float>& x, int rows, int cols,
                                         int batch) {
    std::vector<float> y(static_cast<size_t>(batch) * rows);
    for (int b = 0; b < batch; ++b) {
        for (int r = 0; r < rows; ++r) {
            double sum = 0.0;
            for (int c = 0; c < cols; ++c) {
                sum += static_cast<double>(w[static_cast<size_t>(r) * cols + c]) *
                       static_cast<double>(x[static_cast<size_t>(b) * cols + c]);
            }
            y[static_cast<size_t>(b) * rows + r] = static_cast<float>(sum);
        }
    }
    return y;
}

// Gemma-4: y = x / sqrt(mean(x^2) + eps) * (1 + w), per row of n.
inline std::vector<float> reference_rmsnorm(const std::vector<float>& x, const std::vector<float>& weight, int rows,
                                            int n, float eps) {
    std::vector<float> y(static_cast<size_t>(rows) * n);
    for (int r = 0; r < rows; ++r) {
        double sum_sq = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = x[static_cast<size_t>(r) * n + i];
            sum_sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sum_sq / n + static_cast<double>(eps));
        for (int i = 0; i < n; ++i) {
            y[static_cast<size_t>(r) * n + i] =
                static_cast<float>(x[static_cast<size_t>(r) * n + i] * inv * (1.0 + weight[i]));
        }
    }
    return y;
}

inline double reference_gelu_tanh(double x) {
    return 0.5 * x * (1.0 + std::tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

// ---------------------------------------------------------------------------
// Device buffer (RAII) and copies. Every CUDA call is checked.
// ---------------------------------------------------------------------------
template <class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { allocate(count); }
    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_ != nullptr) {
                (void)cudaFree(ptr_);
            }
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    void allocate(size_t count) {
        if (ptr_ != nullptr) {
            QLOTH_CUDA_CHECK(cudaFree(ptr_));
            ptr_ = nullptr;
        }
        count_ = count;
        void* raw = nullptr;
        QLOTH_CUDA_CHECK(cudaMalloc(&raw, std::max<size_t>(count, 1) * sizeof(T)));
        ptr_ = static_cast<T*>(raw);
    }

    void upload(const T* host, size_t count) {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::upload");
        }
        QLOTH_CUDA_CHECK(cudaMemcpy(ptr_, host, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void upload(const std::vector<T>& host) { upload(host.data(), host.size()); }

    std::vector<T> download(size_t count) const {
        if (count > count_) {
            throw std::out_of_range("DeviceBuffer::download");
        }
        std::vector<T> host(count);
        QLOTH_CUDA_CHECK(cudaMemcpy(host.data(), ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
    std::vector<T> download() const { return download(count_); }

    void zero() { QLOTH_CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T))); }

    T* get() const { return ptr_; }
    size_t size() const { return count_; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

inline const __half* as_half(const DeviceBuffer<uint16_t>& buffer) {
    return reinterpret_cast<const __half*>(buffer.get());
}
inline __half* as_half(DeviceBuffer<uint16_t>& buffer) { return reinterpret_cast<__half*>(buffer.get()); }

}  // namespace qloth::v2::bench
