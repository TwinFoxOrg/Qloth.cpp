#include "qloth_expert_cache.hpp"
#include "qloth_spec_tree.hpp"
#include "qloth_tiered_kv.hpp"
#include <chrono>
#include <cstdio>
#include <numeric>

using namespace qloth::v2;

template<class F> void measure(const char* label, size_t operations, F run) {
    std::array<double, 7> times;
    double checksum = run();
    for (auto& t : times) {
        auto start = std::chrono::steady_clock::now();
        checksum += run();
        t = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now()-start).count()/operations;
    }
    std::sort(times.begin(),times.end());
    std::printf("%s median_ns=%.2f check=%.10g\n",label,times[times.size()/2],checksum);
}

int main() {
    std::mt19937 rng(1212);
    std::uniform_real_distribution<float> noise(-1,1);
    for (int heads : {1,2}) {
        TieredKVConfig config;
        config.n_kv_heads=heads;
        config.attn_scale=0.044f;
        TieredKVCache cache(config);
        std::vector<float> v(heads*512),r(heads*128),q(16*512),out(q.size());
        for (int t=0;t<=2048;++t) {
            for (float& f:v) f=noise(rng);
            for (float& f:r) f=noise(rng);
            if (t==2048) cache.append_tree(v.data(),r.data());
            else cache.append(v.data(),r.data());
        }
        for (float& f:q) f=noise(rng);
        uint16_t mask=1;
        uint8_t depth=0;
        measure(heads==1?"kv_16:1":"kv_16:2",1,[&]{
            cache.attend(q.data(),1,&mask,&depth,out.data());
            return std::accumulate(out.begin(),out.end(),0.0);
        });
    }
    std::vector<ExpertKey> routes(200000);
    for (auto& k:routes) k={uint32_t(rng()%32),uint32_t(rng()%128)};
    for (unsigned capacity : {4096,1024}) {
        CostModel cost;
        cost.cpu_gemv_us_per_expert=1000;
        ExpertHotCache cache(capacity,3160000,cost);
        measure(capacity==4096?"resident":"churn",routes.size(),[&]{
            uint64_t sum=0;
            for (auto k:routes) sum+=cache.lookup(k.layer,k.expert).slot_offset;
            return double(sum);
        });
    }
    std::vector<double> logits(kGemmaVocabSize);
    for (double& x:logits) x=noise(rng)*10;
    measure("sample_top40",1,[&]{
        auto probs=probabilities_from_logits(logits,0.8,40,0.95);
        double hash=0;
        for (size_t i=0; i<probs.size(); ++i) hash+=i*probs[i];
        return hash;
    });
    std::vector<int32_t> prompt(65536);
    for (auto& id:prompt) id=static_cast<int32_t>(rng()%8192);
    measure("sam_per_token",prompt.size(),[&]{
        SuffixAutomatonLookup sam;
        uint64_t sum=0;
        for (auto id:prompt) {
            sam.extend(id);
            const auto match=sam.propose(12);
            sum+=match.earlier_end+match.matched_length;
        }
        return double(sum);
    });
}
