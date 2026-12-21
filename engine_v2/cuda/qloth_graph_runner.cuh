#pragma once
// SegmentedGraphRunner: CUDA-graph replay of a decode step split into segments.
//
// A step is captured once per batch bucket (1, 4, 8, 16) as N segment graphs. Between
// two segments the host may inject a "boundary": an H2D transfer that is ordered against
// the compute stream by events only (no host blocking), optionally preceded by CPU work
// that fills the pinned staging slot (the CPU-fallback boundary, e.g. an expert fetched
// from the SSD-backed cache).
//
// Per-replay data that kernels need (tree masks, depths, expert slots, number of live
// nodes) lives at fixed device addresses per bucket (GraphBucket) and is refreshed with
// one cudaMemcpyAsync before the first segment; kernels read valid_count from device
// memory, so one capture serves any number of live nodes <= bucket size.
//
// Capture-legality rules for Segment callbacks: enqueue kernels / async memset on the
// given stream only; no synchronisation, no cudaMalloc/cudaFree, no pageable memcpy.

#include "qloth_kernels.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace qloth::v2::cuda {

inline constexpr int kGraphBucketCount = 4;
inline constexpr int kGraphMaxNodes = 16;
inline constexpr int kGraphExpertsPerNode = 8;

// Device-resident per-bucket tables (one cudaMemcpyAsync per replay).
struct DeviceTables {
    uint16_t masks[kGraphMaxNodes];                              // C3 ancestor-or-self masks
    int32_t depths[kGraphMaxNodes];                              // C3 depths (RoPE pos = n_past + depth)
    int32_t expert_slots[kGraphMaxNodes * kGraphExpertsPerNode]; // expert-cache slot per (node, top-k)
    int32_t valid_count;                                         // live nodes (<= bucket batch)
    int32_t reserved[3];
};
static_assert(sizeof(DeviceTables) % 16 == 0, "DeviceTables must keep 16-byte granularity");

// Fixed device addresses handed to segment callbacks.
struct GraphBucket {
    int batch = 0;
    DeviceTables* tables = nullptr;
    uint16_t* masks = nullptr;
    int32_t* depths = nullptr;
    int32_t* expert_slots = nullptr;
    int32_t* valid_count = nullptr;
};

struct GraphBoundary {
    enum class Kind {
        kDma,          // copy `host_src` (bytes) to device_dst; no host blocking
        kCpuFallback,  // host waits for the preceding segment, cpu_fn fills pinned staging, then DMA
    };
    Kind kind = Kind::kDma;
    void* device_dst = nullptr;
    size_t bytes = 0;                                   // <= staging slot size
    const void* host_src = nullptr;                     // kDma: source, copied into pinned staging at replay()
    std::function<void(void* pinned, size_t bytes)> cpu_fn;  // kCpuFallback: writes `bytes` into pinned
};

struct GraphReplayPlan {
    std::array<uint16_t, kGraphMaxNodes> masks{};
    std::array<int32_t, kGraphMaxNodes> depths{};
    std::array<int32_t, kGraphMaxNodes * kGraphExpertsPerNode> expert_slots{};
    int valid_count = 0;
    // boundaries[i] sits between segment i and i + 1; empty = no boundaries, otherwise
    // size must equal segment_count - 1 (a boundary with bytes == 0 is a no-op).
    std::vector<GraphBoundary> boundaries;
};

class SegmentedGraphRunner {
public:
    using Segment = std::function<void(const GraphBucket&, cudaStream_t)>;

    struct Options {
        size_t staging_slot_bytes = size_t{1} << 20;  // pinned bytes per boundary slot
        int staging_slots = 8;                        // pinned boundary ring size
        int table_slots = 8;                          // pinned DeviceTables ring size
        int max_boundaries = 8;                       // per replay
    };

    explicit SegmentedGraphRunner(const Options& options);
    SegmentedGraphRunner() : SegmentedGraphRunner(Options{}) {}
    ~SegmentedGraphRunner();
    SegmentedGraphRunner(const SegmentedGraphRunner&) = delete;
    SegmentedGraphRunner& operator=(const SegmentedGraphRunner&) = delete;

    // Captures each callback into its own graph for the bucket (batch in {1,4,8,16}).
    void capture(int batch, const std::vector<Segment>& segments);

    // Enqueues tables copy, all segments and boundaries on the compute stream; returns
    // without waiting. Blocks the host only when a pinned slot is still in flight
    // (ring wrap-around) or for kCpuFallback boundaries.
    void replay(int batch, const GraphReplayPlan& plan);

    // Waits for all queued replays.
    void synchronize();

    const GraphBucket& bucket(int batch) const;
    int segment_count(int batch) const;
    cudaStream_t compute_stream() const { return compute_; }
    cudaStream_t copy_stream() const { return copy_; }

private:
    static int bucket_index(int batch);
    void run_boundary(int index, const GraphBoundary& boundary);
    void destroy() noexcept;

    Options options_;
    GraphBucket buckets_[kGraphBucketCount]{};
    std::vector<cudaGraphExec_t> graphs_[kGraphBucketCount];
    cudaStream_t compute_ = nullptr;
    cudaStream_t copy_ = nullptr;
    unsigned char* boundary_ring_ = nullptr;   // pinned: staging_slots * staging_slot_bytes
    DeviceTables* table_ring_ = nullptr;       // pinned: table_slots DeviceTables
    std::vector<cudaEvent_t> slot_done_;       // recorded on copy_ after each boundary copy
    std::vector<cudaEvent_t> table_done_;      // recorded on compute_ after each tables copy
    std::vector<cudaEvent_t> compute_mark_;    // recorded on compute_ before each boundary
    size_t next_slot_ = 0;
    size_t next_table_slot_ = 0;
};

}  // namespace qloth::v2::cuda
