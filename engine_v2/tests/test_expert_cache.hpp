#pragma once
#include "qloth_test.hpp"
#include "../include/qloth_expert_cache.hpp"

#include <array>
#include <random>
#include <unordered_set>

QTEST(expert_slot_pool_alignment_and_reuse) {
    qloth::v2::VramSlotPool pool(3, 1001);
    QCHECK(pool.slot_bytes() == 1024);
    QCHECK(pool.arena_bytes() == 3072);
    qloth::v2::VramSlotPool::Slot a, b, c, d;
    QCHECK(pool.acquire(a)); QCHECK(pool.acquire(b)); QCHECK(pool.acquire(c));
    QCHECK(a.offset % 256 == 0 && b.offset % 256 == 0 && c.offset % 256 == 0);
    QCHECK(!pool.acquire(d));
    pool.release(b);
    QCHECK(pool.acquire(d));
    QCHECK(d.id == b.id && d.offset == b.offset);
}

QTEST(expert_cache_lru_matches_reference) {
    using namespace qloth::v2;
    CostModel cost; cost.cpu_gemv_us_per_expert = 1000.0;
    ExpertHotCache cache(3, 3160000, cost);
    std::list<ExpertKey> ref;
    std::unordered_set<ExpertKey, ExpertKeyHash> live;
    std::mt19937 rng(91);
    for (int i = 0; i < 500; ++i) {
        const ExpertKey key{static_cast<std::uint32_t>(rng() % 3U), static_cast<std::uint32_t>(rng() % 8U)};
        auto it = std::find(ref.begin(), ref.end(), key);
        if (it != ref.end()) { ref.splice(ref.begin(), ref, it); }
        else {
            if (ref.size() == 3U) { live.erase(ref.back()); ref.pop_back(); }
            ref.push_front(key); live.insert(key);
        }
        const auto got = cache.lookup(key.layer, key.expert, 10.0);
        QCHECK(got.hit || got.promoted);
        QCHECK(cache.lru_order() == std::vector<ExpertKey>(ref.begin(), ref.end()));
        QCHECK(cache.size() == live.size());
    }
}

QTEST(expert_cache_residency_floor) {
    using namespace qloth::v2;
    CostModel cost; cost.cpu_gemv_us_per_expert = 1000.0;
    ExpertHotCache cache(3, 1024, cost, {{0, 2}});
    cache.lookup(0, 0, 10.0); cache.lookup(0, 1, 10.0); cache.lookup(1, 0, 10.0);
    cache.lookup(1, 1, 10.0);
    QCHECK(cache.contains({0, 0}));
    QCHECK(cache.contains({0, 1}));
    QCHECK(!cache.contains({1, 0}));
    QCHECK(cache.contains({1, 1}));
    QCHECK_THROWS(ExpertHotCache(3, 1024, cost, {{0, 2}, {1, 2}}), std::invalid_argument);
}

QTEST(expert_cache_fence_blocks_slot_reuse) {
    using namespace qloth::v2;
    CostModel cost; cost.cpu_gemv_us_per_expert = 1000.0;
    ExpertHotCache cache(1, 3160000, cost);
    const auto first = cache.lookup(0, 0, 10.0, 7);
    QCHECK(first.promoted);
    const auto miss = cache.lookup(0, 1, 10.0, 8);
    QCHECK(miss.cpu_fallback);
    QCHECK(cache.stats().fenced_stalls == 1);
    cache.complete_fence(6);
    QCHECK(cache.lookup(0, 1, 10.0, 8).cpu_fallback);
    cache.complete_fence(7);
    QCHECK(cache.lookup(0, 1, 10.0, 8).promoted);
}

QTEST(expert_cache_cost_gate_both_directions) {
    using namespace qloth::v2;
    const ExpertExtentDesc extent{0, 0, 3160000};
    CostModel c; c.dma_setup_us = 0.0; c.gpu_expert_us = 10.0; c.scheduling_us = 0.0;
    c.cpu_gemv_us_per_expert = 120.0; c.act_transfer_us = 0.0;
    QCHECK_NEAR(c.dma_us(extent.bytes), 131.6666667, 0.01);
    c.pcie_gbps = 24.0;
    QCHECK_NEAR(c.dma_us(extent.bytes), 131.6666667, 0.01);
    QCHECK(decide(c, extent, 1.0) == CacheDecision::CpuFallback);
    c.pcie_gbps = 12.0;
    QCHECK_NEAR(c.dma_us(extent.bytes), 263.3333333, 0.02);
    QCHECK(decide(c, extent, 1.0) == CacheDecision::CpuFallback);
    c.cpu_gemv_us_per_expert = 500.0;
    QCHECK(decide(c, extent, 1.0) == CacheDecision::Promote);
}

QTEST(expert_cache_cpu_fallback_counted) {
    using namespace qloth::v2;
    CostModel cost; cost.cpu_gemv_us_per_expert = 1.0; cost.act_transfer_us = 1.0;
    cost.gpu_expert_us = 100.0; cost.dma_setup_us = 100.0;
    ExpertHotCache cache(1, 1024, cost);
    const auto result = cache.lookup(2, 3, 1.0);
    QCHECK(result.cpu_fallback);
    QCHECK(cache.stats().cpu_fallbacks == 1);
    QCHECK(cache.stats().misses == 1);
}

QTEST(expert_cache_unused_prefetch_charges_link_only) {
    using namespace qloth::v2;
    CostModel cost; cost.pcie_gbps = 24.0; cost.dma_setup_us = 8.0;
    cost.gpu_expert_us = 15.0; cost.scheduling_us = 3.0; cost.cpu_gemv_us_per_expert = 500.0;
    ExpertHotCache cache(1, 3160000, cost);
    const auto result = cache.prefetch(0, 9, 4.0);
    QCHECK(result.promoted);
    QCHECK(cache.stats().bytes_dma == 3160064U);
    QCHECK_NEAR(cache.stats().modeled_ms, (cost.dma_us(3160064) + cost.scheduling_us) / 1000.0, 1e-9);
}

QTEST(expert_cache_zipf_replay_vs_whole_layer) {
    using namespace qloth::v2;
    const auto trace = generate_zipf_trace(400, 30, 128, 8, 1.0, 0.25, 1234);
    const auto trace2 = generate_zipf_trace(400, 30, 128, 8, 1.0, 0.25, 1234);
    QCHECK(trace.size() == trace2.size());
    QCHECK(trace[17][4].experts == trace2[17][4].experts);
    const CostModel cost{24.0, 8.0, 15.0, 500.0, 4.0, 3.0, 0.35};
    constexpr std::size_t bytes = 3160000;
    const auto hot = simulate_hot_cache(trace, 24U * 128U, bytes, cost, 4.0);
    const auto baseline = simulate_whole_layer_offload(trace, 6, 30, 128, bytes, cost);
    std::printf("Zipf hot cache %.4f ms/token; whole-layer N=6 %.4f ms/token\n",
                hot.modeled_ms_per_token, baseline.modeled_ms_per_token);
    QCHECK(hot.modeled_ms_per_token <= baseline.modeled_ms_per_token);
}

QTEST(expert_lazy_index_matches_always_indexed) {
    using namespace qloth::v2;
    CostModel cost;
    cost.cpu_gemv_us_per_expert=1000;
    ExpertHotCache fast(64,1024,cost), indexed(64,1024,cost,{{0,0}});
    std::mt19937 rng(176);
    for (unsigned i=0; i<6000; ++i) {
        const ExpertKey k{uint32_t(rng()%6),uint32_t(rng()%16)};
        const bool pin=i>=1000 && rng()%23==0;
        const auto fence=i+rng()%8;
        auto a=fast.lookup(k.layer,k.expert,1,fence,pin);
        auto b=indexed.lookup(k.layer,k.expert,1,fence,pin);
        QCHECK(a.hit==b.hit && a.promoted==b.promoted && a.cpu_fallback==b.cpu_fallback);
        QCHECK(a.slot_offset==b.slot_offset);
        if (i>=1000 && i%37==0) QCHECK(fast.pin(k)==indexed.pin(k));
        if (i%3==0) QCHECK(fast.unpin(k)==indexed.unpin(k));
        if (i%11==0) { fast.complete_fence(i); indexed.complete_fence(i); }
        QCHECK(fast.lru_order()==indexed.lru_order());
    }
    QCHECK(fast.stats().bytes_dma==indexed.stats().bytes_dma);
}
