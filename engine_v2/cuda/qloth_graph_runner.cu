#include "qloth_graph_runner.cuh"

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace qloth::v2::cuda {
namespace {

constexpr int kBucketBatches[kGraphBucketCount] = {1, 4, 8, 16};

cudaEvent_t create_event() {
    cudaEvent_t event = nullptr;
    QLOTH_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

}  // namespace

int SegmentedGraphRunner::bucket_index(int batch) {
    for (int i = 0; i < kGraphBucketCount; ++i) {
        if (kBucketBatches[i] == batch) {
            return i;
        }
    }
    throw std::invalid_argument("SegmentedGraphRunner: bucket batch must be 1, 4, 8 or 16");
}

SegmentedGraphRunner::SegmentedGraphRunner(const Options& options) : options_(options) {
    if (options_.staging_slot_bytes == 0 || options_.staging_slots < 1 || options_.table_slots < 1 ||
        options_.max_boundaries < 1) {
        throw std::invalid_argument("SegmentedGraphRunner: invalid options");
    }
    try {
        QLOTH_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_, cudaStreamNonBlocking));
        QLOTH_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));

        // Pinned staging is allocated once; replay() never allocates.
        void* pinned = nullptr;
        QLOTH_CUDA_CHECK(cudaMallocHost(&pinned, options_.staging_slot_bytes * options_.staging_slots));
        boundary_ring_ = static_cast<unsigned char*>(pinned);
        pinned = nullptr;
        QLOTH_CUDA_CHECK(cudaMallocHost(&pinned, sizeof(DeviceTables) * options_.table_slots));
        table_ring_ = static_cast<DeviceTables*>(pinned);

        for (int i = 0; i < kGraphBucketCount; ++i) {
            void* device = nullptr;
            QLOTH_CUDA_CHECK(cudaMalloc(&device, sizeof(DeviceTables)));
            QLOTH_CUDA_CHECK(cudaMemsetAsync(device, 0, sizeof(DeviceTables), compute_));
            GraphBucket& bucket = buckets_[i];
            bucket.batch = kBucketBatches[i];
            bucket.tables = static_cast<DeviceTables*>(device);
            unsigned char* base = static_cast<unsigned char*>(device);
            bucket.masks = reinterpret_cast<uint16_t*>(base + offsetof(DeviceTables, masks));
            bucket.depths = reinterpret_cast<int32_t*>(base + offsetof(DeviceTables, depths));
            bucket.expert_slots = reinterpret_cast<int32_t*>(base + offsetof(DeviceTables, expert_slots));
            bucket.valid_count = reinterpret_cast<int32_t*>(base + offsetof(DeviceTables, valid_count));
        }
        for (int i = 0; i < options_.staging_slots; ++i) {
            slot_done_.push_back(create_event());
        }
        for (int i = 0; i < options_.table_slots; ++i) {
            table_done_.push_back(create_event());
        }
        for (int i = 0; i < options_.max_boundaries; ++i) {
            compute_mark_.push_back(create_event());
        }
        QLOTH_CUDA_CHECK(cudaStreamSynchronize(compute_));  // zero-init of the bucket tables finished
    } catch (...) {
        destroy();
        throw;
    }
}

SegmentedGraphRunner::~SegmentedGraphRunner() { destroy(); }

void SegmentedGraphRunner::destroy() noexcept {
    // Best effort: destructors must not throw, so return codes are intentionally ignored.
    if (compute_ != nullptr) {
        (void)cudaStreamSynchronize(compute_);
    }
    if (copy_ != nullptr) {
        (void)cudaStreamSynchronize(copy_);
    }
    for (auto& graphs : graphs_) {
        for (cudaGraphExec_t exec : graphs) {
            (void)cudaGraphExecDestroy(exec);
        }
        graphs.clear();
    }
    for (auto* events : {&slot_done_, &table_done_, &compute_mark_}) {
        for (cudaEvent_t event : *events) {
            (void)cudaEventDestroy(event);
        }
        events->clear();
    }
    for (GraphBucket& bucket : buckets_) {
        if (bucket.tables != nullptr) {
            (void)cudaFree(bucket.tables);
        }
        bucket = GraphBucket{};
    }
    if (table_ring_ != nullptr) {
        (void)cudaFreeHost(table_ring_);
        table_ring_ = nullptr;
    }
    if (boundary_ring_ != nullptr) {
        (void)cudaFreeHost(boundary_ring_);
        boundary_ring_ = nullptr;
    }
    if (copy_ != nullptr) {
        (void)cudaStreamDestroy(copy_);
        copy_ = nullptr;
    }
    if (compute_ != nullptr) {
        (void)cudaStreamDestroy(compute_);
        compute_ = nullptr;
    }
}

const GraphBucket& SegmentedGraphRunner::bucket(int batch) const { return buckets_[bucket_index(batch)]; }

int SegmentedGraphRunner::segment_count(int batch) const {
    return static_cast<int>(graphs_[bucket_index(batch)].size());
}

void SegmentedGraphRunner::capture(int batch, const std::vector<Segment>& segments) {
    const int index = bucket_index(batch);
    if (segments.empty()) {
        throw std::invalid_argument("SegmentedGraphRunner::capture: no segments");
    }
    if (!graphs_[index].empty()) {
        throw std::logic_error("SegmentedGraphRunner::capture: bucket already captured");
    }
    std::vector<cudaGraphExec_t> execs;
    try {
        for (const Segment& segment : segments) {
            QLOTH_CUDA_CHECK(cudaStreamBeginCapture(compute_, cudaStreamCaptureModeThreadLocal));
            try {
                segment(buckets_[index], compute_);
            } catch (...) {
                cudaGraph_t broken = nullptr;
                (void)cudaStreamEndCapture(compute_, &broken);  // leave capture mode before propagating
                if (broken != nullptr) {
                    (void)cudaGraphDestroy(broken);
                }
                throw;
            }
            cudaGraph_t graph = nullptr;
            QLOTH_CUDA_CHECK(cudaStreamEndCapture(compute_, &graph));
            cudaGraphExec_t exec = nullptr;
            const cudaError_t status = cudaGraphInstantiate(&exec, graph, 0ULL);
            (void)cudaGraphDestroy(graph);
            QLOTH_CUDA_CHECK(status);
            execs.push_back(exec);
        }
    } catch (...) {
        for (cudaGraphExec_t exec : execs) {
            (void)cudaGraphExecDestroy(exec);
        }
        throw;
    }
    graphs_[index] = std::move(execs);
}

void SegmentedGraphRunner::run_boundary(int index, const GraphBoundary& boundary) {
    if (boundary.bytes == 0) {
        return;
    }
    if (boundary.bytes > options_.staging_slot_bytes || boundary.device_dst == nullptr) {
        throw std::invalid_argument("SegmentedGraphRunner: invalid boundary (size or destination)");
    }
    if (boundary.kind == GraphBoundary::Kind::kDma && boundary.host_src == nullptr) {
        throw std::invalid_argument("SegmentedGraphRunner: DMA boundary needs host_src");
    }
    if (boundary.kind == GraphBoundary::Kind::kCpuFallback && !boundary.cpu_fn) {
        throw std::invalid_argument("SegmentedGraphRunner: CPU-fallback boundary needs cpu_fn");
    }

    const size_t slot = next_slot_++ % static_cast<size_t>(options_.staging_slots);
    // The previous copy out of this pinned slot must be finished before the host rewrites it.
    // This only blocks when the ring wraps around faster than the GPU drains it.
    QLOTH_CUDA_CHECK(cudaEventSynchronize(slot_done_[slot]));
    void* staging = boundary_ring_ + slot * options_.staging_slot_bytes;
    if (boundary.kind == GraphBoundary::Kind::kDma) {
        std::memcpy(staging, boundary.host_src, boundary.bytes);
    }

    // compute -> copy ordering: the destination may still be read by the previous segment.
    QLOTH_CUDA_CHECK(cudaEventRecord(compute_mark_[index], compute_));
    QLOTH_CUDA_CHECK(cudaStreamWaitEvent(copy_, compute_mark_[index], 0));
    if (boundary.kind == GraphBoundary::Kind::kCpuFallback) {
        QLOTH_CUDA_CHECK(cudaEventSynchronize(compute_mark_[index]));  // host waits for the segment
        boundary.cpu_fn(staging, boundary.bytes);
    }
    QLOTH_CUDA_CHECK(cudaMemcpyAsync(boundary.device_dst, staging, boundary.bytes, cudaMemcpyHostToDevice, copy_));
    QLOTH_CUDA_CHECK(cudaEventRecord(slot_done_[slot], copy_));
    // copy -> compute ordering: the next segment consumes the uploaded data.
    QLOTH_CUDA_CHECK(cudaStreamWaitEvent(compute_, slot_done_[slot], 0));
}

void SegmentedGraphRunner::replay(int batch, const GraphReplayPlan& plan) {
    const int index = bucket_index(batch);
    const std::vector<cudaGraphExec_t>& graphs = graphs_[index];
    if (graphs.empty()) {
        throw std::logic_error("SegmentedGraphRunner::replay: bucket not captured");
    }
    if (plan.valid_count < 0 || plan.valid_count > batch) {
        throw std::invalid_argument("SegmentedGraphRunner::replay: valid_count outside [0, batch]");
    }
    const size_t segment_total = graphs.size();
    if (!plan.boundaries.empty() && plan.boundaries.size() != segment_total - 1) {
        throw std::invalid_argument("SegmentedGraphRunner::replay: boundaries.size() must be segments - 1");
    }
    if (plan.boundaries.size() > static_cast<size_t>(options_.max_boundaries)) {
        throw std::invalid_argument("SegmentedGraphRunner::replay: too many boundaries");
    }

    // Tables: pinned staging slot -> bucket device tables, ordered before segment 0.
    const size_t table_slot = next_table_slot_++ % static_cast<size_t>(options_.table_slots);
    QLOTH_CUDA_CHECK(cudaEventSynchronize(table_done_[table_slot]));
    DeviceTables& staged = table_ring_[table_slot];
    std::memset(&staged, 0, sizeof(staged));
    std::memcpy(staged.masks, plan.masks.data(), sizeof(staged.masks));
    std::memcpy(staged.depths, plan.depths.data(), sizeof(staged.depths));
    std::memcpy(staged.expert_slots, plan.expert_slots.data(), sizeof(staged.expert_slots));
    staged.valid_count = plan.valid_count;
    QLOTH_CUDA_CHECK(cudaMemcpyAsync(buckets_[index].tables, &staged, sizeof(DeviceTables), cudaMemcpyHostToDevice,
                                     compute_));
    QLOTH_CUDA_CHECK(cudaEventRecord(table_done_[table_slot], compute_));

    for (size_t s = 0; s < segment_total; ++s) {
        QLOTH_CUDA_CHECK(cudaGraphLaunch(graphs[s], compute_));
        if (s + 1 < segment_total && !plan.boundaries.empty()) {
            run_boundary(static_cast<int>(s), plan.boundaries[s]);
        }
    }
}

void SegmentedGraphRunner::synchronize() {
    QLOTH_CUDA_CHECK(cudaStreamSynchronize(compute_));
    QLOTH_CUDA_CHECK(cudaStreamSynchronize(copy_));
}

}  // namespace qloth::v2::cuda
