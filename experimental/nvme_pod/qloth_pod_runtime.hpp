#pragma once
// Qloth-Pod Containerized Subagent Scheduler & Dynamic Top-P Expert Router
// Drop-in header for qloth.cpp (llama.cpp Patches 3, 4, 5)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace qloth {

struct NeuralCgroup {
    std::string profile;
    int32_t max_expert_id = 104;  // Matryoshka slice limit (32=Tier1, 80=Tier1+2, 104=Full)
    int32_t k_min = 4;
    int32_t k_max = 6;
    float   top_p = 0.85f;
    int32_t loop_k = 1;           // Qloth-Loop passes on L8..L19 (1, 2, or 3)
    bool    use_ngram = true;
    std::string role_lora;        // Empty = base orchestrator
};

inline NeuralCgroup make_pod_cgroup(const std::string& profile) {
    if (profile == "orchestrator") return {"orchestrator", 104, 4, 6, 0.85f, 2, true,  ""};
    if (profile == "pod-light")    return {"pod-light",     32, 4, 4, 0.80f, 1, false, "summarizer"};
    if (profile == "pod-code")     return {"pod-code",     104, 4, 6, 0.88f, 2, true,  "coder"};
    if (profile == "pod-mcp")      return {"pod-mcp",       80, 4, 5, 0.85f, 1, false, "mcp_caller"};
    if (profile == "pod-verify")   return {"pod-verify",   104, 5, 6, 0.88f, 2, true,  "reviewer"};
    throw std::invalid_argument("Unknown Qloth-Pod profile: " + profile);
}

struct RoutedExpert {
    int32_t expert_id;
    float   weight;
};

// Patch 3: Matryoshka-Masked Dynamic Top-P Expert Router (skips low-mass experts to cut bandwidth)
inline std::vector<RoutedExpert> route_dynamic_top_p(
    const std::vector<float>& router_logits,
    const NeuralCgroup& cgroup
) {
    const int32_t n = std::min<int32_t>(static_cast<int32_t>(router_logits.size()), cgroup.max_expert_id);
    if (n <= 0) return {};

    // Softmax over permitted Matryoshka expert range [0, n)
    float max_l = router_logits[0];
    for (int32_t i = 1; i < n; ++i) max_l = std::max(max_l, router_logits[i]);
    std::vector<float> probs(n);
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        probs[i] = std::exp(router_logits[i] - max_l);
        sum += probs[i];
    }
    for (int32_t i = 0; i < n; ++i) probs[i] = static_cast<float>(probs[i] / sum);

    // Partial sort top k_max experts
    const int32_t k_cap = std::min<int32_t>(n, cgroup.k_max);
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k_cap, idx.end(),
                      [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });

    std::vector<RoutedExpert> selected;
    selected.reserve(k_cap);
    float cum_p = 0.0f;
    for (int32_t r = 0; r < k_cap; ++r) {
        const int32_t eid = idx[r];
        selected.push_back({eid, probs[eid]});
        cum_p += probs[eid];
        if (static_cast<int32_t>(selected.size()) >= cgroup.k_min && cum_p >= cgroup.top_p) {
            break;
        }
    }
    // Renormalize selected expert weights
    float norm = 0.0f;
    for (const auto& e : selected) norm += e.weight;
    if (norm > 0.0f) {
        for (auto& e : selected) e.weight /= norm;
    }
    return selected;
}

// Abstract KV Cache interface matching llama.cpp's llama_kv_cache_seq_cp / seq_rm
struct IKvCacheBackend {
    virtual ~IKvCacheBackend() = default;
    virtual void seq_cp(int32_t src_seq, int32_t dst_seq, int32_t p0, int32_t p1) = 0;
    virtual void seq_rm(int32_t seq_id, int32_t p0, int32_t p1) = 0;
};

struct PodSlot {
    std::string pod_id;
    int32_t seq_id;
    int32_t parent_seq_id;
    int32_t fork_pos;
    NeuralCgroup cgroup;
    bool active = true;
};

class QlothPodScheduler {
public:
    explicit QlothPodScheduler(IKvCacheBackend& kv) : kv_(kv) {}

    // Docker-style 0ms CoW fork of parent's prefix KV pages
    const PodSlot& spawn_pod(
        const std::string& pod_id,
        const std::string& profile,
        int32_t parent_seq_id,
        int32_t parent_pos,
        bool fork_kv
    ) {
        if (pods_.count(pod_id)) throw std::runtime_error("Duplicate pod_id: " + pod_id);
        const int32_t child_seq = next_seq_id_++;
        if (fork_kv && parent_pos > 0) {
            kv_.seq_cp(parent_seq_id, child_seq, 0, parent_pos);
        }
        PodSlot slot{pod_id, child_seq, parent_seq_id, fork_kv ? parent_pos : 0, make_pod_cgroup(profile), true};
        return pods_.emplace(pod_id, std::move(slot)).first->second;
    }

    // Immediate "docker rm": free private KV pages upon <join> without touching parent KV
    void join_and_destroy_pod(const std::string& pod_id) {
        auto it = pods_.find(pod_id);
        if (it == pods_.end()) throw std::runtime_error("Unknown pod_id: " + pod_id);
        kv_.seq_rm(it->second.seq_id, it->second.fork_pos, -1);
        pods_.erase(it);
    }

    size_t active_pod_count() const noexcept { return pods_.size(); }

private:
    IKvCacheBackend& kv_;
    int32_t next_seq_id_ = 1;
    std::unordered_map<std::string, PodSlot> pods_;
};

}  // namespace qloth
