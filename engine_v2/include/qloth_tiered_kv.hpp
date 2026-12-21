#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <utility>

namespace qloth::v2 {
inline uint16_t f32_to_f16(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x), sign = (u >> 16) & 0x8000u;
    uint32_t e = (u >> 23) & 255u, m = u & 0x7fffffu;
    if (e == 255) return static_cast<uint16_t>(sign | 0x7c00u | (m ? ((m >> 13) | 0x200u) : 0));
    int exp = static_cast<int>(e) - 127 + 15;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        m |= 0x800000u;
        unsigned shift = static_cast<unsigned>(14 - exp);
        uint32_t q = m >> shift, rem = m & ((1u << shift) - 1);
        if (rem > (1u << (shift - 1)) || (rem == (1u << (shift - 1)) && (q & 1))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t q = m >> 13, rem = m & 8191u;
    if (rem > 4096u || (rem == 4096u && (q & 1))) {
        if (++q == 1024) { q = 0; if (++exp == 31) return static_cast<uint16_t>(sign | 0x7c00u); }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | q);
}
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u, u;
    if (!e) {
        if (!m) u = sign;
        else { int exp = -14; while (!(m & 1024u)) { m <<= 1; --exp; } u = sign | (static_cast<uint32_t>(exp + 127) << 23) | ((m & 1023u) << 13); }
    } else if (e == 31) u = sign | 0x7f800000u | (m << 13);
    else u = sign | ((e + 112u) << 23) | (m << 13);
    return std::bit_cast<float>(u);
}
inline void rope_neox_proportional(float *x, double pos, double theta = 1e6, int rotary_pairs = 64, int head_dim = 512) {
    if (!x || head_dim <= 0 || head_dim % 2 || rotary_pairs < 0 || rotary_pairs > head_dim / 2 || !(theta > 0)) throw std::invalid_argument("invalid RoPE parameters");
    // Proportional RoPE uses the full head dimension in theta^(-2i/head_dim).
    for (int i = 0; i < rotary_pairs; ++i) { double a = pos * std::pow(theta, -2.0 * i / head_dim); float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a)); float v = x[i], w = x[i + head_dim / 2]; x[i] = v*c-w*s; x[i+head_dim/2] = v*s+w*c; }
}
inline void pack_rotary(const float *k, float *kr) { for (int i=0;i<64;++i) { kr[i]=k[i]; kr[i+64]=k[i+256]; } }
inline void unpack_rotary(const float *v, const float *kr, float *k) { std::copy_n(v,512,k); for (int i=0;i<64;++i) { k[i]=kr[i]; k[i+256]=kr[i+64]; } }

struct TieredKVConfig {
    int n_q_heads = 16, n_kv_heads = 1, head_dim = 512;
    int rotary_pairs = 64, rotary_second_offset = 256;
    int page_tokens = 256, hot_window = 256, group = 128;
    float attn_scale = 1.0f;
    void validate() const {
        if (n_q_heads != 16 || (n_kv_heads != 1 && n_kv_heads != 2) || head_dim != 512 || rotary_pairs != 64 || rotary_second_offset != 256 || page_tokens != 256 || hot_window != 256 || group != 128 || !std::isfinite(attn_scale)) throw std::invalid_argument("unsupported global KV configuration");
    }
};
// Each page is per KV head: 81920 nibble bytes, then 256*5 little-endian
// half scales, then 256*5 little-endian half zeros. Low nibble is even.
inline constexpr size_t kv_nibble_bytes = 256*320, kv_meta_bytes = 256*5*2, kv_page_bytes = kv_nibble_bytes+2*kv_meta_bytes;
inline void kv_store_u16(uint8_t *p, uint16_t x) { p[0]=static_cast<uint8_t>(x); p[1]=static_cast<uint8_t>(x>>8); }
inline uint16_t kv_load_u16(const uint8_t *p) { return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1])<<8)); }
inline void quantize_kv_token(const uint16_t *src, uint8_t *page, size_t t) {
    if (t >= 256) throw std::out_of_range("page token");
    for (size_t g=0;g<5;++g) {
        float lo=std::numeric_limits<float>::infinity(), hi=-lo;
        for (size_t i=0;i<128;++i) { float x=f16_to_f32(src[g*128+i]); if (!std::isfinite(x)) throw std::invalid_argument("nonfinite KV"); lo=std::min(lo,x); hi=std::max(hi,x); }
        uint16_t zh=f32_to_f16(lo), sh=f32_to_f16((hi-lo)/15); float z=f16_to_f32(zh), s=f16_to_f32(sh);
        if (!std::isfinite(s)) throw std::invalid_argument("KV scale overflow");
        kv_store_u16(page+kv_nibble_bytes+(t*5+g)*2,sh); kv_store_u16(page+kv_nibble_bytes+kv_meta_bytes+(t*5+g)*2,zh);
        for (size_t i=0;i<128;i+=2) {
            auto quant=[&](size_t j) { if (s==0) return 0; float v=std::clamp((f16_to_f32(src[g*128+j])-z)/s,0.0f,15.0f); float fl=std::floor(v), d=v-fl; return static_cast<int>(fl)+(d>0.5f || (d==0.5f && (static_cast<int>(fl)&1))); };
            page[t*320+g*64+i/2]=static_cast<uint8_t>(quant(i) | (quant(i+1)<<4));
        }
    }
}
inline void dequantize_kv_token(const uint8_t *page, size_t t, float *dst) {
    if (t >= 256) throw std::out_of_range("page token");
    for (size_t g=0;g<5;++g) { float s=f16_to_f32(kv_load_u16(page+kv_nibble_bytes+(t*5+g)*2)), z=f16_to_f32(kv_load_u16(page+kv_nibble_bytes+kv_meta_bytes+(t*5+g)*2)); for(size_t i=0;i<128;++i) { uint8_t b=page[t*320+g*64+i/2]; dst[g*128+i]=static_cast<float>((b >> (4*(i%2)))&15)*s+z; } }
}
class TieredKVCache {
public:
    explicit TieredKVCache(TieredKVConfig config = {}) : cfg_(config) { cfg_.validate(); }
    size_t size() const { return count_; }
    size_t tree_size() const { return tree_.size(); }
    size_t cold_pages() const { return cold_.size(); }
    const std::vector<uint8_t>& cold_page(size_t page, size_t head) const { return cold_.at(page).at(head); }
    int kv_head(int qhead) const { if(qhead<0 || qhead>=cfg_.n_q_heads) throw std::out_of_range("q head"); return qhead/(cfg_.n_q_heads/cfg_.n_kv_heads); }
    // Input V is [kv_head][512], KR is [kv_head][128].
    void append(const float *v, const float *kr) { hot_.push_back(make_token(v,kr)); ++count_; demote(); }
    void append_tree(const float *v, const float *kr) { if(tree_.size() == 16) throw std::length_error("tree full"); tree_.push_back(make_token(v,kr)); }
    void clear_tree() { tree_.clear(); }
    void commit_tree_path(const std::vector<size_t>& path) {
        std::array<bool,16> seen{}; for(size_t i:path) { if(i>=tree_.size() || seen[i]) throw std::invalid_argument("invalid tree path"); seen[i]=true; }
        for(size_t i:path) { hot_.push_back(std::move(tree_[i])); ++count_; demote(); } tree_.clear();
    }
    // Output [node][q_head][512]. masks are ancestor-or-self bits; depths
    // supply C3 positions (RoPE is applied by caller before insertion).
    void attend(const float *q, size_t nodes, const uint16_t *masks, const uint8_t *depths, float *out) const { attention(q,nodes,masks,depths,out,false); }
    void attend_reference(const float *q, size_t nodes, const uint16_t *masks, const uint8_t *depths, float *out) const { attention(q,nodes,masks,depths,out,true); }
private:
    using Token=std::vector<uint16_t>;
    TieredKVConfig cfg_; size_t count_=0; std::vector<Token> hot_, tree_; std::vector<std::vector<std::vector<uint8_t>>> cold_;
    Token make_token(const float *v,const float *kr) const {
        if(!v || !kr) throw std::invalid_argument("null KV");
        Token t(static_cast<size_t>(cfg_.n_kv_heads)*640);
        for (int h=0; h<cfg_.n_kv_heads; ++h) {
            for (int i=0; i<640; ++i) {
                const auto half=f32_to_f16(i<512 ? v[h*512+i] : kr[h*128+i-512]);
                if ((half & 0x7c00u)==0x7c00u) throw std::invalid_argument("nonfinite or out of range KV");
                t[static_cast<size_t>(h)*640+i]=half;
            }
        }
        return t;
    }
    void demote() {
        if(hot_.size()<512) return;
        std::vector<std::vector<uint8_t>> page(static_cast<size_t>(cfg_.n_kv_heads),std::vector<uint8_t>(kv_page_bytes));
        for(int h=0;h<cfg_.n_kv_heads;++h) for(size_t t=0;t<256;++t) quantize_kv_token(hot_[t].data()+h*640,page[h].data(),t);
        cold_.push_back(std::move(page)); hot_.erase(hot_.begin(),hot_.begin()+256);
    }
    template<class F> void visit(int h,uint16_t mask,F f) const {
        std::array<float,640> x{};
        for(const auto& p:cold_) for(size_t t=0;t<256;++t) { dequantize_kv_token(p[h].data(),t,x.data()); f(x.data()); }
        auto visit_token=[&](const Token& t) { for(int i=0;i<640;++i) x[i]=f16_to_f32(t[static_cast<size_t>(h)*640+i]); f(x.data()); };
        for(const auto& t:hot_) visit_token(t);
        for(size_t i=0;i<tree_.size();++i) if(mask & (uint16_t(1)<<i)) visit_token(tree_[i]);
    }
    // A token is decoded once per KV head, shared by all queries in its group.
    // Transposing Q exposes independent dot products to SIMD while preserving
    // the reduction order within each head (including the two RoPE slices).
    template<size_t N>
    void attend_group(const float* q, int kv, uint16_t mask, float* out) const {
        alignas(64) float query[512][N];
        alignas(64) double acc[N][512]{};
        double maxima[N], sums[N]{};
        std::fill_n(maxima, N, -std::numeric_limits<double>::infinity());
        for (size_t h=0; h<N; ++h)
            for (size_t i=0; i<512; ++i) query[i][h]=q[h*512+i];

        visit(kv, mask, [&](const float* x) {
            alignas(64) double scores[N]{};
            auto dot = [&](size_t begin, size_t end, const float* keys) {
                for (size_t i=begin; i<end; ++i) {
                    const double k=keys[i-begin];
                    for (size_t h=0; h<N; ++h) scores[h]+=query[i][h]*k;
                }
            };
            dot(0,64,x+512);
            dot(64,256,x+64);
            dot(256,320,x+576);
            dot(320,512,x+320);
            for (size_t h=0; h<N; ++h) {
                const double s=scores[h]*cfg_.attn_scale;
                if (s>maxima[h]) {
                    const double scale=std::exp(maxima[h]-s);
                    sums[h]=sums[h]*scale+1;
                    for (size_t i=0; i<512; ++i) acc[h][i]=acc[h][i]*scale+x[i];
                    maxima[h]=s;
                } else {
                    const double w=std::exp(s-maxima[h]);
                    sums[h]+=w;
                    for (size_t i=0; i<512; ++i) acc[h][i]+=w*x[i];
                }
            }
        });
        for (size_t h=0; h<N; ++h)
            for (size_t i=0; i<512; ++i) out[h*512+i]=static_cast<float>(acc[h][i]/sums[h]);
    }

    void attention(const float *q,size_t nodes,const uint16_t *masks,const uint8_t *depths,float *out,bool reference) const {
        if(!q || !out || (nodes && (!masks || !depths)) || nodes>tree_.size()) throw std::invalid_argument("invalid attention input");
        for(size_t n=0;n<nodes;++n) { if ((masks[n] & ~((uint32_t(1)<<tree_.size())-1)) || !(masks[n] & (uint16_t(1)<<n)) || depths[n]>=16) throw std::invalid_argument("invalid tree mask or depth");
          if (!reference) {
              const size_t offset=n*cfg_.n_q_heads*512;
              if (cfg_.n_kv_heads==1) {
                  attend_group<16>(q+offset,0,masks[n],out+offset);
              } else {
                  for (int kv=0; kv<2; ++kv) {
                      const size_t start=offset+kv*8*512;
                      attend_group<8>(q+start,kv,masks[n],out+start);
                  }
              }
              continue;
          }
          for(int h=0;h<cfg_.n_q_heads;++h) {
            const float *query=q+(n*cfg_.n_q_heads+h)*512; float *dst=out+(n*cfg_.n_q_heads+h)*512;
            auto score=[&](const float *x) { double s=0; for(int i=0;i<512;++i) { int j=i<64?512+i:(i>=256 && i<320?576+i-256:i); s+=static_cast<double>(query[i])*x[j]; } return s*cfg_.attn_scale; };
            std::array<double,512> acc{}; double max=-std::numeric_limits<double>::infinity(), sum=0;
            visit(kv_head(h),masks[n],[&](const float*x){ max=std::max(max,score(x)); }); visit(kv_head(h),masks[n],[&](const float*x){ double w=std::exp(score(x)-max); sum+=w; for(int i=0;i<512;++i) acc[i]+=w*x[i]; });
            for(int i=0;i<512;++i) dst[i]=sum?static_cast<float>(acc[i]/sum):0;
          }
        }
    }
};
class SWAKVCache {
public:
    explicit SWAKVCache(size_t heads=8, size_t dim=256, size_t window=1024) : heads_(heads),dim_(dim),window_(window),k_(heads*dim*window),v_(heads*dim*window) { if(!heads || !dim || !window) throw std::invalid_argument("invalid SWA dimensions"); }
    void append(const float *k,const float *v) { if(!k || !v) throw std::invalid_argument("null SWA KV"); size_t off=(count_%window_)*heads_*dim_; for(size_t i=0;i<heads_*dim_;++i) { k_[off+i]=f32_to_f16(k[i]); v_[off+i]=f32_to_f16(v[i]); } ++count_; }
    size_t size() const { return std::min(count_,window_); }
    size_t count() const { return count_; }
    // Absolute token position; older overwritten entries are rejected.
    void get(size_t pos,float *k,float *v) const { if(pos>=count_ || count_-pos>window_ || !k || !v) throw std::out_of_range("SWA position"); size_t off=(pos%window_)*heads_*dim_; for(size_t i=0;i<heads_*dim_;++i) { k[i]=f16_to_f32(k_[off+i]); v[i]=f16_to_f32(v_[off+i]); } }
private: size_t heads_,dim_,window_,count_=0; std::vector<uint16_t> k_,v_;
};
} // namespace qloth::v2
