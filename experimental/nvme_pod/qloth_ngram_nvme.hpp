#pragma once
// Qloth-1-40B Host/NVMe N-gram Knowledge Reader (O_DIRECT + Bounded 256MB LRU Cache)
// Drop-in header for qloth.cpp (llama.cpp Patch 2)

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace qloth {

constexpr uint32_t kDefaultNgramBuckets = 1u << 24;  // 16,777,216 buckets
constexpr uint32_t kDefaultNgramDim = 1152;          // Exact multiple of 128 (TPU MXU) & 32 (GGML Q4_0)
constexpr uint32_t kQ4_0BlockWeights = 32;
constexpr uint32_t kQ4_0BlockBytes = 18;             // 2-byte f16 scale + 16-byte 4-bit quants
constexpr size_t   kSectorAlign = 4096;

inline constexpr size_t q4_0_row_bytes(uint32_t ngram_dim = kDefaultNgramDim) {
    return (ngram_dim / kQ4_0BlockWeights) * kQ4_0BlockBytes;  // 648 bytes for d=1152
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct NgramPair {
    uint32_t bigram_bucket;
    uint32_t trigram_bucket;
};

inline NgramPair compute_ngram_buckets(
    uint32_t prev2_tok,
    uint32_t prev1_tok,
    uint32_t curr_tok,
    uint32_t num_buckets = kDefaultNgramBuckets
) noexcept {
    const uint64_t mask = static_cast<uint64_t>(num_buckets - 1);
    const uint64_t h2 = splitmix64(((static_cast<uint64_t>(prev1_tok) << 32) | curr_tok) ^ 0x514C4F544832ULL);
    const uint64_t h3 = splitmix64(
        splitmix64((static_cast<uint64_t>(prev2_tok) << 32) | prev1_tok) ^
        (static_cast<uint64_t>(curr_tok) * 0x9e3779b97f4a7c15ULL) ^ 0x514C4F544833ULL
    );
    return {
        static_cast<uint32_t>(h2 & mask),
        static_cast<uint32_t>(h3 & mask),
    };
}

class NvmeNgramTable {
public:
    NvmeNgramTable(
        const std::string& bin_path,
        size_t lru_budget_mb = 256,
        uint32_t num_buckets = kDefaultNgramBuckets,
        uint32_t ngram_dim = kDefaultNgramDim,
        bool use_o_direct = true
    )
        : num_buckets_(num_buckets),
          ngram_dim_(ngram_dim),
          row_bytes_(q4_0_row_bytes(ngram_dim)),
          max_lru_entries_(std::max<size_t>(1, (lru_budget_mb * 1024ULL * 1024ULL) / row_bytes_)) {
        int flags = O_RDONLY;
#ifdef O_DIRECT
        if (use_o_direct) flags |= O_DIRECT;
#endif
        fd_ = ::open(bin_path.c_str(), flags);
        if (fd_ < 0 && use_o_direct) {
            // Fallback gracefully on tmpfs/filesystems without O_DIRECT support
            fd_ = ::open(bin_path.c_str(), O_RDONLY);
            o_direct_active_ = false;
        } else {
            o_direct_active_ = use_o_direct && (fd_ >= 0);
        }
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open N-gram table file: " + bin_path);
        }
        if (posix_memalign(reinterpret_cast<void**>(&aligned_io_buf_), kSectorAlign, kSectorAlign * 2) != 0) {
            ::close(fd_);
            throw std::runtime_error("Failed to allocate 4KB-aligned O_DIRECT buffer");
        }
    }

    ~NvmeNgramTable() {
        if (aligned_io_buf_) std::free(aligned_io_buf_);
        if (fd_ >= 0) ::close(fd_);
    }

    NvmeNgramTable(const NvmeNgramTable&) = delete;
    NvmeNgramTable& operator=(const NvmeNgramTable&) = delete;

    const std::vector<uint8_t>& fetch_q4_row(uint32_t bucket_idx) {
        auto it = index_.find(bucket_idx);
        if (it != index_.end()) {
            ++hits_;
            lru_.splice(lru_.begin(), lru_, it->second);
            return it->second->second;
        }
        ++misses_;

        std::vector<uint8_t> row(row_bytes_);
        const off_t byte_off = static_cast<off_t>(bucket_idx) * static_cast<off_t>(row_bytes_);
        const off_t aligned_off = (byte_off / static_cast<off_t>(kSectorAlign)) * static_cast<off_t>(kSectorAlign);
        const size_t in_page = static_cast<size_t>(byte_off - aligned_off);
        const size_t read_len = (in_page + row_bytes_ <= kSectorAlign) ? kSectorAlign : (kSectorAlign * 2);

        const ssize_t nread = ::pread(fd_, aligned_io_buf_, read_len, aligned_off);
        if (nread < static_cast<ssize_t>(in_page + row_bytes_)) {
            throw std::runtime_error("Short read on N-gram NVMe table");
        }
        std::memcpy(row.data(), aligned_io_buf_ + in_page, row_bytes_);

        lru_.emplace_front(bucket_idx, std::move(row));
        index_[bucket_idx] = lru_.begin();
        if (lru_.size() > max_lru_entries_) {
            index_.erase(lru_.back().first);
            lru_.pop_back();
        }
        return lru_.front().second;
    }

    bool o_direct_active() const noexcept { return o_direct_active_; }
    size_t row_bytes() const noexcept { return row_bytes_; }
    size_t max_lru_entries() const noexcept { return max_lru_entries_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    double hit_rate() const noexcept {
        const uint64_t tot = hits_ + misses_;
        return tot ? static_cast<double>(hits_) / static_cast<double>(tot) : 0.0;
    }

private:
    int fd_ = -1;
    bool o_direct_active_ = false;
    uint8_t* aligned_io_buf_ = nullptr;
    uint32_t num_buckets_;
    uint32_t ngram_dim_;
    size_t row_bytes_;
    size_t max_lru_entries_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;

    std::list<std::pair<uint32_t, std::vector<uint8_t>>> lru_;
    std::unordered_map<uint32_t, decltype(lru_)::iterator> index_;
};

}  // namespace qloth
