#pragma once
#include "qloth_test.hpp"
#include "qloth_tiered_kv.hpp"
#include <random>
using namespace qloth::v2;

QTEST(tiered_half_rope_and_packing) {
    for(unsigned i=0;i<65536;++i) { auto h=static_cast<uint16_t>(i); if ((h&0x7c00)!=0x7c00 || !(h&1023)) QCHECK(f32_to_f16(f16_to_f32(h))==h); }
    QCHECK(f32_to_f16(1.00048828125f)==0x3c00); QCHECK(std::isnan(f16_to_f32(f32_to_f16(NAN))));
    std::array<float,512> v{},k{},q{},original{}; for(int i=0;i<512;++i) v[i]=k[i]=q[i]=original[i]=std::sin(i*0.03f);
    rope_neox_proportional(k.data(),7); for(int i=0;i<512;++i) if(i>=64 && (i<256 || i>=320)) QCHECK(k[i]==v[i]);
    float kr[128],rec[512]; pack_rotary(k.data(),kr); unpack_rotary(v.data(),kr,rec); for(int i=0;i<512;++i) QCHECK(rec[i]==k[i]);
    rope_neox_proportional(k.data(),-7); for(int i=0;i<512;++i) QCHECK_NEAR(k[i],original[i],2e-6);
    auto q2=q,k2=v; rope_neox_proportional(q.data(),23); rope_neox_proportional(v.data(),11); rope_neox_proportional(q2.data(),12); double a=0,b=0; for(int i=0;i<512;++i) { a+=q[i]*v[i]; b+=q2[i]*k2[i]; } QCHECK_NEAR(a,b,2e-5);
    std::vector<uint8_t> page(kv_page_bytes); std::array<uint16_t,640> src{}; for(int i=0;i<640;++i) src[i]=f32_to_f16(i<128?3.0f:static_cast<float>(i%16)); quantize_kv_token(src.data(),page.data(),0);
    QCHECK(page[0]==0); QCHECK(kv_load_u16(page.data()+kv_nibble_bytes)==0); QCHECK(page[64]==0x10); QCHECK(page[65]==0x32); float deq[640]; dequantize_kv_token(page.data(),0,deq); for(int i=0;i<640;++i) QCHECK_NEAR(deq[i],i<128?3.0f:static_cast<float>(i%16),0);
}

QTEST(tiered_attention_and_tree) {
    for(int heads: {1,2}) for(float mean: {0.0f,1.0f}) {
        TieredKVConfig cfg; cfg.n_kv_heads=heads; cfg.attn_scale=0.04f; TieredKVCache cache(cfg); std::mt19937 rng(42+heads); std::normal_distribution<float> normal(0,1);
        size_t count=heads==1?1300:2100; std::vector<float> all(count*heads*640),v(heads*512),kr(heads*128);
        for(size_t t=0;t<count;++t) { for(float& x:v) x=mean+normal(rng);
        for(int h=0;h<heads;++h) { float k[512]; std::copy_n(v.data()+h*512,512,k); rope_neox_proportional(k,static_cast<double>(t)); pack_rotary(k,kr.data()+h*128); for(int i=0;i<512;++i) all[(t*heads+h)*640+i]=v[h*512+i]; for(int i=0;i<128;++i) all[(t*heads+h)*640+512+i]=kr[h*128+i]; } cache.append(v.data(),kr.data()); }
        QCHECK(cache.cold_pages()==(count-256)/256); QCHECK(cache.kv_head(7)==0); QCHECK(cache.kv_head(8)==(heads==2?1:0));
        for(float& x:v) x=mean+normal(rng);
        for(int h=0;h<heads;++h) { float k[512]; std::copy_n(v.data()+h*512,512,k); rope_neox_proportional(k,static_cast<double>(count)); pack_rotary(k,kr.data()+h*128); }
        cache.append_tree(v.data(),kr.data()); std::vector<float> q(16*512),out(q.size()),ref(q.size()),truth(q.size()); for(float& x:q) x=normal(rng); uint16_t mask=1; uint8_t depth=0; cache.attend(q.data(),1,&mask,&depth,out.data()); cache.attend_reference(q.data(),1,&mask,&depth,ref.data());
        for(int h=0;h<16;++h) { int kh=cache.kv_head(h); std::vector<double> scores(count+1); double mx=-1e300; for(size_t t=0;t<=count;++t) { double s=0; for(int i=0;i<512;++i) { float x; if(t==count) x=i<64?kr[kh*128+i]:(i>=256&&i<320?kr[kh*128+64+i-256]:v[kh*512+i]); else { const float *p=&all[(t*heads+kh)*640]; x=p[i<64?512+i:(i>=256&&i<320?576+i-256:i)]; } s+=q[h*512+i]*x; } scores[t]=s*cfg.attn_scale; mx=std::max(mx,scores[t]); } double sum=0; for(double& s:scores) {s=std::exp(s-mx); sum+=s;} for(int i=0;i<512;++i) { double a=0; for(size_t t=0;t<count;++t) a+=scores[t]*all[(t*heads+kh)*640+i]; a+=scores[count]*v[kh*512+i]; truth[h*512+i]=static_cast<float>(a/sum); } }
        double err=0,base=0,dot=0,aa=0,bb=0,maxerr=0,refmax=0,refdot=0,refaa=0,refbb=0; for(size_t i=0;i<out.size();++i) { refdot+=double(out[i])*ref[i]; refaa+=double(out[i])*out[i]; refbb+=double(ref[i])*ref[i]; double d=out[i]-truth[i]; err+=d*d; base+=truth[i]*truth[i]; dot+=out[i]*truth[i]; aa+=out[i]*out[i]; bb+=truth[i]*truth[i]; maxerr=std::max(maxerr,std::abs(d)); refmax=std::max(refmax,std::abs(double(out[i]-ref[i]))); }
        double cosine=dot/std::sqrt(aa*bb); std::printf("KV GQA %d context %zu mean %.0f: rms=%.7f rel_rms=%.6f cosine=%.8f max_abs=%.7f online_ref_max=%.9g online_ref_cos=%.9f\n",16/heads,count,mean,std::sqrt(err/out.size()),std::sqrt(err/base),cosine,maxerr,refmax,refdot/std::sqrt(refaa*refbb)); QCHECK(refmax<1e-4); QCHECK(refdot/std::sqrt(refaa*refbb)>0.99999); QCHECK(cosine>0.995); if(mean!=0) QCHECK(std::sqrt(err/base)<0.05); // zero-mean V: attention output norm ~1/sqrt(ctx), so rel-RMS is denominator-dominated
    }
    TieredKVCache c; std::vector<float> v(512),r(128),q(3*16*512),o(q.size()); for(int n=0;n<3;++n) { std::fill(v.begin(),v.end(),float(n+1)); std::fill(r.begin(),r.end(),float(n+1)); c.append_tree(v.data(),r.data()); }
    uint16_t masks[3]={1,3,5}; uint8_t depths[3]={0,1,1}; c.attend(q.data(),3,masks,depths,o.data()); QCHECK_NEAR(o[16*512],1.5,1e-6); QCHECK_NEAR(o[2*16*512],2,1e-6); c.commit_tree_path({0,2}); QCHECK(c.size()==2 && c.tree_size()==0); std::fill(v.begin(),v.end(),0); std::fill(r.begin(),r.end(),0); c.append_tree(v.data(),r.data()); uint16_t m=1; uint8_t d=0; c.attend(q.data(),1,&m,&d,o.data()); QCHECK_NEAR(o[0],4.0/3,1e-6);
}
QTEST(tiered_swa_wrap) { SWAKVCache c(1,1); float k,v; for(int i=0;i<1100;++i) { k=float(i); v=-k; c.append(&k,&v); } QCHECK(c.size()==1024); QCHECK_THROWS(c.get(75,&k,&v),std::out_of_range); for(size_t i=76;i<1100;++i) { c.get(i,&k,&v); QCHECK(k==float(i)); QCHECK(v==-float(i)); } }

QTEST(grouped_kv_tree_parity) {
    using namespace qloth::v2;
    std::mt19937 rng(37);
    std::uniform_real_distribution<float> random(-2,2);
    for (int heads : {1,2}) {
        TieredKVConfig cfg;
        cfg.n_kv_heads=heads;
        cfg.attn_scale=0.25f;
        TieredKVCache cache(cfg);
        std::vector<float> v(heads*512), kr(heads*128), q(4*16*512), out(q.size()), ref(q.size());
        for (int i=0; i<516; ++i) {
            for(auto& x:v) x=random(rng);
            for(auto& x:kr) x=random(rng);
            if(i<512) cache.append(v.data(),kr.data());
            else cache.append_tree(v.data(),kr.data());
        }
        for(auto& x:q) x=random(rng);
        uint16_t masks[]={1,3,5,13};
        uint8_t depths[]={0,1,1,2};
        cache.attend(q.data(),4,masks,depths,out.data());
        cache.attend_reference(q.data(),4,masks,depths,ref.data());
        for(size_t i=0;i<q.size();++i) QCHECK_NEAR(out[i],ref[i],1e-5);
        v[0]=65536;
        QCHECK_THROWS(cache.append(v.data(),kr.data()),std::invalid_argument);
    }
}
