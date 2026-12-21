// Native C++17 unit test & micro-benchmark for qloth_ngram_nvme.hpp + qloth_pod_runtime.hpp
#include "qloth_ngram_nvme.hpp"
#include "qloth_pod_runtime.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

struct MockKvBackend : public qloth::IKvCacheBackend {
    int cp_calls = 0;
    int rm_calls = 0;
    int32_t last_cp_len = 0;
    void seq_cp(int32_t, int32_t, int32_t p0, int32_t p1) override {
        ++cp_calls;
        last_cp_len = p1 - p0;
    }
    void seq_rm(int32_t, int32_t, int32_t) override { ++rm_calls; }
};

int main() {
    // 1. Test NVMe O_DIRECT + Bounded LRU on a 4096-bucket Q4_0 N-gram table (d=1152 -> 648 B/row)
    const uint32_t test_buckets = 4096;
    const size_t row_bytes = qloth::q4_0_row_bytes(1152);
    assert(row_bytes == 648);

    const std::string tmp_path = "/tmp/qloth_test_ngram_q4_0.bin";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        std::vector<uint8_t> buf(row_bytes, 0);
        for (uint32_t b = 0; b < test_buckets; ++b) {
            buf[0] = static_cast<uint8_t>(b & 0xFF);
            buf[1] = static_cast<uint8_t>((b >> 8) & 0xFF);
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(row_bytes));
        }
        // Pad to 4KB boundary for O_DIRECT
        std::vector<uint8_t> pad(4096, 0);
        ofs.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
    }

    {
        qloth::NvmeNgramTable tbl(tmp_path, /*lru_budget_mb=*/1, test_buckets, 1152, /*use_o_direct=*/true);
        const auto pair = qloth::compute_ngram_buckets(100, 200, 300, test_buckets);
        const auto& r1 = tbl.fetch_q4_row(pair.bigram_bucket);
        assert(r1[0] == static_cast<uint8_t>(pair.bigram_bucket & 0xFF));
        assert(r1[1] == static_cast<uint8_t>((pair.bigram_bucket >> 8) & 0xFF));

        // Benchmark 10,000 hot-skewed lookups (Zipf-like: 90% hot 256 buckets, 10% cold)
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10000; ++i) {
            uint32_t b = (i % 10 == 0) ? static_cast<uint32_t>((i * 37) % test_buckets) : static_cast<uint32_t>(i % 256);
            (void)tbl.fetch_q4_row(b);
        }
        auto t1 = std::chrono::steady_clock::now();
        double us_per_lookup = std::chrono::duration<double, std::micro>(t1 - t0).count() / 10000.0;
        std::cout << "[PASS] NvmeNgramTable: row_bytes=" << tbl.row_bytes()
                  << " o_direct=" << tbl.o_direct_active()
                  << " hit_rate=" << (tbl.hit_rate() * 100.0) << "%"
                  << " avg_lookup=" << us_per_lookup << " us/row\n";
        assert(tbl.hit_rate() > 0.85);
    }
    std::remove(tmp_path.c_str());

    // 2. Test Dynamic Top-P Router & Matryoshka Tier Masking
    std::vector<float> logits(104, -5.0f);
    logits[2] = 6.0f; logits[7] = 5.0f; logits[15] = 4.0f; logits[28] = 3.5f;
    logits[86] = 9.0f; // Tier3 Code Specialist (must be masked out for pod-light!)

    auto light_sel = qloth::route_dynamic_top_p(logits, qloth::make_pod_cgroup("pod-light"));
    assert(light_sel.size() == 4);
    for (const auto& e : light_sel) assert(e.expert_id < 32);

    auto code_sel = qloth::route_dynamic_top_p(logits, qloth::make_pod_cgroup("pod-code"));
    assert(code_sel[0].expert_id == 86); // Tier3 Code Specialist selected!
    assert(code_sel.size() == 4);        // Confident token -> early stop at k_min=4 (saves 33% MoE read!)
    std::cout << "[PASS] Dynamic Top-P Router: pod-light max_id<32 OK, pod-code selected E86 & pruned k=" << code_sel.size() << "\n";

    // 3. Test Qloth-Pod Docker-style 1 Orchestrator + 4 Parallel Pods CoW Fork & GC
    MockKvBackend kv;
    qloth::QlothPodScheduler sched(kv);
    sched.spawn_pod("p1", "pod-light",  0, 20000, true);
    sched.spawn_pod("p2", "pod-code",   0, 20000, true);
    sched.spawn_pod("p3", "pod-mcp",    0, 20000, true);
    sched.spawn_pod("p4", "pod-verify", 0, 20000, true);
    assert(sched.active_pod_count() == 4);
    assert(kv.cp_calls == 4 && kv.last_cp_len == 20000);

    for (const char* pid : {"p1", "p2", "p3", "p4"}) sched.join_and_destroy_pod(pid);
    assert(sched.active_pod_count() == 0);
    assert(kv.rm_calls == 4);
    std::cout << "[PASS] QlothPodScheduler: 4 parallel pods CoW-forked (20K prefix, 0 copy) & GC'd cleanly!\n";
    return 0;
}
