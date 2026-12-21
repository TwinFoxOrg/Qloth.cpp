#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <random>
#include <set>
#include <tuple>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qloth::v2 {

struct ExpertKey {
    std::uint32_t layer = 0;
    std::uint32_t expert = 0;
    friend bool operator==(const ExpertKey &, const ExpertKey &) = default;
};

struct ExpertKeyHash {
    std::size_t operator()(const ExpertKey & key) const noexcept {
        const std::uint64_t packed = (static_cast<std::uint64_t>(key.layer) << 32U) | key.expert;
        return std::hash<std::uint64_t>{}(packed);
    }
};

struct ExpertExtentDesc {
    std::uint32_t layer = 0;
    std::uint32_t expert = 0;
    std::size_t bytes = 0;
};

class VramSlotPool {
public:
    struct Slot { std::size_t id = 0; std::size_t offset = 0; };

    VramSlotPool(std::size_t slot_count, std::size_t slot_bytes) : count_(slot_count), bytes_(round_up(slot_bytes, 256U)) {
        if (slot_count == 0 || slot_bytes == 0) throw std::invalid_argument("slot pool dimensions must be nonzero");
        if (count_ > std::numeric_limits<std::size_t>::max() / bytes_) throw std::overflow_error("slot pool size overflow");
        free_.reserve(count_);
        for (std::size_t i = count_; i > 0; --i) free_.push_back(i - 1U);
    }

    bool acquire(Slot & slot) {
        if (free_.empty()) return false;
        const auto id = free_.back();
        free_.pop_back();
        in_use_[id] = true;
        slot = {id, id * bytes_};
        return true;
    }
    void release(Slot slot) {
        if (slot.id >= count_ || slot.offset != slot.id * bytes_) throw std::invalid_argument("invalid slot");
        if (!in_use_[slot.id]) throw std::logic_error("slot is not acquired");
        in_use_[slot.id] = false;
        free_.push_back(slot.id);
    }
    std::size_t capacity() const noexcept { return count_; }
    std::size_t slot_bytes() const noexcept { return bytes_; }
    std::size_t arena_bytes() const noexcept { return count_ * bytes_; }
    std::size_t available() const noexcept { return free_.size(); }

private:
    static std::size_t round_up(std::size_t n, std::size_t alignment) {
        if (n > std::numeric_limits<std::size_t>::max() - (alignment - 1U)) throw std::overflow_error("slot size overflow");
        return (n + alignment - 1U) / alignment * alignment;
    }
    std::size_t count_;
    std::size_t bytes_;
    std::vector<std::size_t> free_;
    std::vector<bool> in_use_ = std::vector<bool>(count_, false);
};

struct CostModel {
    double pcie_gbps = 24.0;
    double dma_setup_us = 8.0;
    double gpu_expert_us = 15.0;
    double cpu_gemv_us_per_expert = 140.0;
    double act_transfer_us = 4.0;
    double scheduling_us = 3.0;
    double overlap_fraction = 0.0;

    double dma_us(std::size_t bytes) const {
        if (pcie_gbps <= 0.0) return std::numeric_limits<double>::infinity();
        return dma_setup_us + static_cast<double>(bytes) / (pcie_gbps * 1000.0);
    }
    double promotion_us(std::size_t bytes, double predicted_reuse) const {
        const double reuse = std::max(1.0, predicted_reuse);
        const double dma = dma_us(bytes);
        const double exposed = dma * (1.0 - std::clamp(overlap_fraction, 0.0, 1.0));
        return (exposed + gpu_expert_us + scheduling_us) / reuse;
    }
    double cpu_us() const { return cpu_gemv_us_per_expert + act_transfer_us; }
};

enum class CacheDecision { Promote, CpuFallback };
inline CacheDecision decide(const CostModel & cost, const ExpertExtentDesc & extent, double predicted_reuse) {
    return cost.promotion_us(extent.bytes, predicted_reuse) < cost.cpu_us()
        ? CacheDecision::Promote : CacheDecision::CpuFallback;
}

struct CacheStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t promotions = 0;
    std::uint64_t cpu_fallbacks = 0;
    std::uint64_t evictions = 0;
    std::uint64_t fenced_stalls = 0;
    std::uint64_t bytes_dma = 0;
    double modeled_ms = 0.0;
};

class ExpertHotCache {
public:
    struct LookupResult { bool hit = false; bool promoted = false; bool cpu_fallback = false; std::size_t slot_offset = 0; };
    struct EntryView { ExpertKey key; std::size_t slot_offset; std::size_t bytes; std::uint64_t last_read_fence; bool pinned; };

    ExpertHotCache(std::size_t capacity, std::size_t slot_bytes, CostModel cost = {},
                   std::unordered_map<std::uint32_t, std::size_t> floors = {})
        : pool_(capacity, slot_bytes), capacity_(capacity), slot_bytes_(pool_.slot_bytes()), cost_(cost), floors_(std::move(floors)) {
        std::size_t sum = 0;
        for (const auto & [layer, floor] : floors_) { (void)layer; if (floor > capacity_ - sum) throw std::invalid_argument("layer residency floors exceed capacity"); sum += floor; }
        indexed_ = !floors_.empty();
        entries_.reserve(capacity_);
        free_slots_.reserve(capacity_);
        slots_.resize(capacity_);
        for (std::size_t i = 0; i < capacity_; ++i) { VramSlotPool::Slot slot; if (!pool_.acquire(slot)) throw std::logic_error("slot pool initialization failed"); slots_[i] = slot; free_slots_.push_back(i); }
    }

    CacheDecision decide(const ExpertKey & key, double predicted_reuse) const {
        return qloth::v2::decide(cost_, {key.layer, key.expert, slot_bytes_}, predicted_reuse);
    }
    LookupResult lookup(std::uint32_t layer, std::uint32_t expert, double predicted_reuse = 1.0,
                        std::uint64_t read_fence = 0, bool pin = false) {
        if (pin) enable_index();
        const ExpertKey key{layer, expert};
        auto found = entries_.find(key);
        if (found != entries_.end()) {
            Entry & e = found->second;
            touch_entry(e, key);
            if (pin) {
                if (e.pins == 0) remove_eligible(key, e);
                ++e.pins;
            }
            e.last_read_fence = std::max(e.last_read_fence, read_fence);
            ++stats_.hits;
            stats_.modeled_ms += cost_.gpu_expert_us / 1000.0;
            return {true, false, false, slots_[e.slot_index].offset};
        }
        ++stats_.misses;
        const ExpertExtentDesc extent{layer, expert, slot_bytes_};
        if (qloth::v2::decide(cost_, extent, predicted_reuse) == CacheDecision::CpuFallback) {
            ++stats_.cpu_fallbacks;
            stats_.modeled_ms += cost_.cpu_us() / 1000.0;
            return {false, false, true, 0};
        }
        if (free_slots_.empty()) evict_one();
        if (free_slots_.empty()) {
            ++stats_.fenced_stalls;
            ++stats_.cpu_fallbacks;
            stats_.modeled_ms += cost_.cpu_us() / 1000.0;
            return {false, false, true, 0};
        }
        const auto slot_index = free_slots_.back();
        free_slots_.pop_back();
        lru_.push_front(key);
        const auto touch = ++touch_sequence_;
        entries_.emplace(key, Entry{slot_index, slot_bytes_, read_fence, pin ? 1U : 0U, touch, lru_.begin()});
        if (indexed_) {
            ++layer_residents_[layer];
            if (!pin) add_eligible(key, touch);
            refresh_candidate(layer);
        }
        ++stats_.promotions;
        stats_.bytes_dma += slot_bytes_;
        stats_.modeled_ms += (cost_.dma_us(slot_bytes_) + cost_.gpu_expert_us + cost_.scheduling_us) / 1000.0;
        return {false, true, false, slots_[slot_index].offset};
    }
    LookupResult prefetch(std::uint32_t layer, std::uint32_t expert, double predicted_reuse = 1.0,
                          std::uint64_t read_fence = 0) {
        const auto result = lookup(layer, expert, predicted_reuse, read_fence);
        if (result.hit || result.promoted) stats_.modeled_ms -= cost_.gpu_expert_us / 1000.0;
        if (result.cpu_fallback) {
            --stats_.cpu_fallbacks;
            stats_.modeled_ms -= cost_.cpu_us() / 1000.0;
        }
        return result;
    }
    LookupResult lookup(std::uint32_t layer, const std::vector<std::uint32_t> & experts_topk,
                        double predicted_reuse = 1.0, std::uint64_t read_fence = 0) {
        LookupResult last;
        for (const auto expert : experts_topk) last = lookup(layer, expert, predicted_reuse, read_fence);
        return last;
    }
    bool unpin(const ExpertKey & key) {
        const auto it = entries_.find(key);
        if (it == entries_.end() || it->second.pins == 0) return false;
        if (it->second.pins == 1U) add_eligible(key, it->second.touch_sequence);
        --it->second.pins;
        refresh_candidate(key.layer);
        return true;
    }
    bool pin(const ExpertKey & key) {
        const auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        enable_index();
        if (it->second.pins == 0U) remove_eligible(key, it->second);
        ++it->second.pins;
        return true;
    }
    void complete_fence(std::uint64_t sequence) {
        completed_fence_ = std::max(completed_fence_, sequence);
        // Preserve release order without shifting the tail for every completed DMA.
        auto keep = pending_.begin();
        for (const auto & p : pending_) {
            if (p.fence <= completed_fence_) free_slots_.push_back(p.slot_index);
            else *keep++ = p;
        }
        pending_.erase(keep, pending_.end());
    }
    const CacheStats & stats() const noexcept { return stats_; }
    std::size_t size() const noexcept { return entries_.size(); }
    std::size_t capacity() const noexcept { return capacity_; }
    std::uint64_t completed_fence() const noexcept { return completed_fence_; }
    bool contains(const ExpertKey & key) const { return entries_.find(key) != entries_.end(); }
    std::vector<ExpertKey> lru_order() const { return {lru_.begin(), lru_.end()}; }
    std::vector<EntryView> entries_lru() const {
        std::vector<EntryView> result;
        for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
            const auto & e = entries_.at(*it);
            result.push_back({*it, slots_[e.slot_index].offset, e.bytes, e.last_read_fence, e.pins != 0});
        }
        return result;
    }

private:
    struct Entry { std::size_t slot_index; std::size_t bytes; std::uint64_t last_read_fence; std::size_t pins; std::uint64_t touch_sequence; std::list<ExpertKey>::iterator lru; };
    struct PendingSlot { std::size_t slot_index; std::uint64_t fence; };
    using Candidate = std::tuple<std::uint64_t, std::uint32_t, std::uint32_t>;
    struct LayerCandidates { std::set<std::pair<std::uint64_t, std::uint32_t>> unpinned; };
    // Without layer floors or pins, the tail of the LRU is the exact victim.
    // Construct the ordered index only once, on the first pin.
    bool indexed_ = false;
    void enable_index() {
        if (indexed_) return;
        for (const auto & [key, entry] : entries_) {
            ++layer_residents_[key.layer];
            add_eligible(key, entry.touch_sequence);
        }
        for (const auto & item : layer_residents_) refresh_candidate(item.first);
        indexed_ = true;
    }
    void remove_candidate(std::uint32_t layer) {
        const auto it = layer_candidate_.find(layer);
        if (it != layer_candidate_.end()) { eviction_candidates_.erase(it->second); layer_candidate_.erase(it); }
    }
    void refresh_candidate(std::uint32_t layer) {
        remove_candidate(layer);
        const auto residents = layer_residents_.find(layer);
        const auto floor_it = floors_.find(layer);
        const std::size_t floor = floor_it == floors_.end() ? 0U : floor_it->second;
        const auto bucket = layer_unpinned_.find(layer);
        if (residents == layer_residents_.end() || residents->second <= floor || bucket == layer_unpinned_.end() || bucket->second.unpinned.empty()) return;
        const auto oldest = *bucket->second.unpinned.begin();
        const Candidate candidate{oldest.first, layer, oldest.second};
        eviction_candidates_.insert(candidate);
        layer_candidate_[layer] = candidate;
    }
    void add_eligible(const ExpertKey & key, std::uint64_t touch) {
        layer_unpinned_[key.layer].unpinned.emplace(touch, key.expert);
    }
    void remove_eligible(const ExpertKey & key, const Entry & entry) {
        remove_candidate(key.layer);
        auto bucket = layer_unpinned_.find(key.layer);
        if (bucket != layer_unpinned_.end()) bucket->second.unpinned.erase({entry.touch_sequence, key.expert});
        refresh_candidate(key.layer);
    }
    void touch_entry(Entry & entry, const ExpertKey & key) {
        lru_.splice(lru_.begin(), lru_, entry.lru);
        const auto previous = entry.touch_sequence;
        entry.touch_sequence = ++touch_sequence_;
        if (!indexed_ || entry.pins != 0U) return;
        auto & eligible = layer_unpinned_.at(key.layer).unpinned;
        const bool oldest = eligible.begin()->first == previous;
        auto node = eligible.extract({previous, key.expert});
        node.value().first = entry.touch_sequence;
        eligible.insert(eligible.end(), std::move(node));
        if (oldest) refresh_candidate(key.layer);
    }
    void evict_one() {
        if (lru_.empty()) return;
        ExpertKey key = lru_.back();
        if (indexed_) {
            if (eviction_candidates_.empty()) return;
            const auto & candidate = *eviction_candidates_.begin();
            key = {std::get<1>(candidate), std::get<2>(candidate)};
        }
        auto found = entries_.find(key);
        if (found == entries_.end()) throw std::logic_error("stale eviction candidate");
        const Entry entry = found->second;
        if (indexed_) {
            layer_unpinned_.at(key.layer).unpinned.erase({entry.touch_sequence, key.expert});
            --layer_residents_[key.layer];
            refresh_candidate(key.layer);
        }
        entries_.erase(found);
        lru_.erase(entry.lru);
        ++stats_.evictions;
        if (entry.last_read_fence <= completed_fence_) free_slots_.push_back(entry.slot_index);
        else pending_.push_back({entry.slot_index, entry.last_read_fence});
    }
    VramSlotPool pool_;
    std::size_t capacity_;
    std::size_t slot_bytes_;
    CostModel cost_;
    std::unordered_map<std::uint32_t, std::size_t> floors_;
    std::unordered_map<ExpertKey, Entry, ExpertKeyHash> entries_;
    std::list<ExpertKey> lru_;
    std::unordered_map<std::uint32_t, std::size_t> layer_residents_;
    std::unordered_map<std::uint32_t, LayerCandidates> layer_unpinned_;
    std::set<Candidate> eviction_candidates_;
    std::unordered_map<std::uint32_t, Candidate> layer_candidate_;
    std::uint64_t touch_sequence_ = 0;
    std::vector<VramSlotPool::Slot> slots_;
    std::vector<std::size_t> free_slots_;
    std::list<PendingSlot> pending_;
    CacheStats stats_;
    std::uint64_t completed_fence_ = 0;
};

struct RouteStep { std::uint32_t layer = 0; std::vector<std::uint32_t> experts; };
using RouteTrace = std::vector<std::vector<RouteStep>>;

class ZipfRouteGenerator {
public:
    ZipfRouteGenerator(std::uint32_t layers, std::uint32_t experts, std::size_t top_k,
                       double skew = 1.0, double temporal_locality = 0.0, std::uint32_t seed = 42)
        : layers_(layers), experts_(experts), top_k_(top_k), skew_(skew), locality_(std::clamp(temporal_locality, 0.0, 1.0)), rng_(seed) {
        if (layers == 0 || experts == 0 || top_k == 0 || top_k > experts || skew < 0.0) throw std::invalid_argument("invalid Zipf generator dimensions");
        permutations_.resize(layers_);
        previous_.resize(layers_);
        for (auto & p : permutations_) { p.resize(experts_); for (std::uint32_t i = 0; i < experts_; ++i) p[i] = i; std::shuffle(p.begin(), p.end(), rng_); }
        weights_.reserve(experts_);
        for (std::uint32_t i = 1; i <= experts_; ++i) weights_.push_back(1.0 / std::pow(static_cast<double>(i), skew_));
        distribution_ = std::discrete_distribution<std::uint32_t>(weights_.begin(), weights_.end());
    }
    RouteTrace generate(std::size_t tokens) {
        RouteTrace trace(tokens);
        for (auto & token : trace) {
            token.reserve(layers_);
            for (std::uint32_t layer = 0; layer < layers_; ++layer) {
                std::vector<std::uint32_t> chosen;
                chosen.reserve(top_k_);
                auto add = [&chosen](std::uint32_t value) { if (std::find(chosen.begin(), chosen.end(), value) == chosen.end()) chosen.push_back(value); };
                if (!previous_[layer].empty() && std::bernoulli_distribution(locality_)(rng_)) {
                    const std::size_t retain = std::min(previous_[layer].size(), top_k_ - 1U);
                    for (std::size_t i = 0; i < retain; ++i) add(previous_[layer][i]);
                }
                while (chosen.size() < top_k_) add(permutations_[layer][distribution_(rng_)]);
                previous_[layer] = chosen;
                token.push_back({layer, std::move(chosen)});
            }
        }
        return trace;
    }
private:
    std::uint32_t layers_;
    std::uint32_t experts_;
    std::size_t top_k_;
    double skew_;
    double locality_;
    std::mt19937 rng_;
    std::vector<std::vector<std::uint32_t>> permutations_;
    std::vector<std::vector<std::uint32_t>> previous_;
    std::vector<double> weights_;
    std::discrete_distribution<std::uint32_t> distribution_;
};

struct ReplayResult { double modeled_ms_per_token = 0.0; CacheStats stats; };

inline RouteTrace generate_zipf_trace(std::size_t tokens, std::uint32_t layers = 30, std::uint32_t experts = 128,
                                      std::size_t top_k = 8, double skew = 1.0,
                                      double temporal_locality = 0.0, std::uint32_t seed = 42) {
    return ZipfRouteGenerator(layers, experts, top_k, skew, temporal_locality, seed).generate(tokens);
}

inline ReplayResult simulate_hot_cache(const RouteTrace & trace, std::size_t capacity_experts,
                                       std::size_t expert_bytes, const CostModel & cost = {},
                                       double predicted_reuse = 1.0,
                                       std::unordered_map<std::uint32_t, std::size_t> floors = {}) {
    ExpertHotCache cache(capacity_experts, expert_bytes, cost, std::move(floors));
    for (const auto & token : trace) for (const auto & step : token) {
        for (const auto expert : step.experts) cache.lookup(step.layer, expert, predicted_reuse);
    }
    ReplayResult result;
    result.stats = cache.stats();
    result.modeled_ms_per_token = trace.empty() ? 0.0 : result.stats.modeled_ms / static_cast<double>(trace.size());
    return result;
}

inline ReplayResult simulate_whole_layer_offload(const RouteTrace & trace, std::size_t cpu_layers,
                                                std::size_t total_layers, std::uint32_t experts_per_layer = 128,
                                                std::size_t expert_bytes = 3160000, const CostModel & cost = {},
                                                bool offload_first_layers = true) {
    ReplayResult result;
    for (const auto & token : trace) for (const auto & step : token) {
        const bool cpu = offload_first_layers ? step.layer < cpu_layers : step.layer >= total_layers - std::min(cpu_layers, total_layers);
        for (const auto expert : step.experts) {
            (void)expert;
            if (cpu) { ++result.stats.cpu_fallbacks; result.stats.modeled_ms += cost.cpu_us() / 1000.0; }
            else { ++result.stats.hits; result.stats.modeled_ms += cost.gpu_expert_us / 1000.0; }
        }
    }
    (void)experts_per_layer;
    (void)expert_bytes;
    result.modeled_ms_per_token = trace.empty() ? 0.0 : result.stats.modeled_ms / static_cast<double>(trace.size());
    result.stats.bytes_dma = 0;
    return result;
}

} // namespace qloth::v2
