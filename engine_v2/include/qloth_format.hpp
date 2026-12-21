#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace qloth::v2 {
inline constexpr char QLOTH_MAGIC[8] = {'Q','L','O','T','H','V','2','\0'};
inline constexpr uint32_t QLOTH_VERSION=2, PACKING_REVISION=1;
enum QlothFlags : uint32_t { QLOTH_FLAG_KEQV_FUSED=1, QLOTH_FLAG_EXPERT_INDEPENDENT=2, QLOTH_FLAG_W4A16_PACKED=4, QLOTH_FLAG_TIERED_KV_READY=8, QLOTH_FLAG_GGML_PASSTHROUGH=16 };
enum class QlothDType : uint32_t { F32=0, F16=1, BF16=2, W4A16=3, GGML_PASSTHROUGH=4 };
struct FormatError : std::runtime_error { using std::runtime_error::runtime_error; };
inline uint64_t checked_add(uint64_t a,uint64_t b) { if (b>UINT64_MAX-a) throw FormatError("integer overflow"); return a+b; }
inline uint64_t checked_mul(uint64_t a,uint64_t b) { if (a && b>UINT64_MAX/a) throw FormatError("integer overflow"); return a*b; }
inline uint64_t align_up(uint64_t n,uint64_t a) { return checked_add(n,a-1)&~(a-1); }
inline uint32_t u32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1])<<8 | uint32_t(p[2])<<16 | uint32_t(p[3])<<24; }
inline uint64_t u64(const uint8_t* p) { return uint64_t(u32(p)) | uint64_t(u32(p+4))<<32; }
inline bool zero(const uint8_t* p,size_t n) { for(size_t i=0;i<n;++i) if(p[i]) return false; return true; }
inline uint64_t w4a16_nbytes(uint32_t rows,uint32_t cols,uint32_t g) {
 if (!rows || !cols || (g!=64 && g!=128)) throw FormatError("invalid W4A16 dimensions");
 auto p=align_up(cols,g); if(p>UINT32_MAX) throw FormatError("padded columns overflow");
 auto s=checked_mul(checked_mul(rows,p/g),2); return checked_add(checked_add(align_up(checked_mul(rows,p)/2,64),align_up(s,64)),s);
}
inline float half_to_float(uint16_t h) {
 uint32_t sign=uint32_t(h&0x8000)<<16, exp=(h>>10)&31, mant=h&1023, bits;
 if (!exp) { if (!mant) bits=sign; else { int e=-14; while (!(mant&1024)) { mant<<=1; --e; } mant&=1023; bits=sign | uint32_t(e+127)<<23 | mant<<13; } }
 else if(exp==31) bits=sign|0x7f800000u|mant<<13;
 else bits=sign|((exp+112)<<23)|(mant<<13);
 return std::bit_cast<float>(bits);
}
inline std::vector<float> dequantize_w4a16(const uint8_t* blob,size_t nbytes,uint32_t rows,uint32_t cols,uint32_t g) {
 if(nbytes!=w4a16_nbytes(rows,cols,g) || !blob) throw FormatError("incorrect W4A16 size");
 uint64_t p=align_up(cols,g), ng=p/g, pb=uint64_t(rows)*p/2, so=align_up(pb,64), sb=uint64_t(rows)*ng*2, zo=so+align_up(sb,64);
 if(!zero(blob+pb,so-pb)||!zero(blob+so+sb,zo-so-sb)) throw FormatError("nonzero W4A16 padding");
 std::vector<float> out(checked_mul(rows,cols));
 for(uint64_t r=0;r<rows;++r) for(uint64_t c=0;c<p;++c) {
  auto b=blob[(r*p+c)/2]; auto q=(b>>((c%2)*4))&15;
  if(c>=cols) { if(q) throw FormatError("nonzero W4A16 tail"); continue; }
  auto i=(r*ng+c/g)*2; uint16_t sh=uint16_t(blob[so+i])|uint16_t(blob[so+i+1])<<8, zh=uint16_t(blob[zo+i])|uint16_t(blob[zo+i+1])<<8;
  out[r*cols+c]=float(q)*half_to_float(sh)+half_to_float(zh);
 }
 return out;
}
struct QlothHeader { char magic[8]{}; uint32_t version{},packing_revision{},flags{},header_size{},tensor_entry_size{},expert_entry_size{}; uint64_t file_size{},meta_json_offset{},meta_json_size{},tensor_table_offset{},tensor_count{},expert_table_offset{},expert_count{},payload_offset{},payload_size{}; uint8_t reserved[24]{}; };
struct QlothTensorEntry { char name[64]{}; uint32_t dtype{},ndim{},shape[4]{},group_size{},padded_cols{}; uint64_t offset{},nbytes{}; uint32_t aux{}; uint8_t reserved[12]{}; };
struct QlothExpertEntry { uint32_t layer_id{},expert_id{},dtype{},group_size{},hidden{},ffn{},hidden_padded{},ffn_padded{}; uint64_t extent_offset{},extent_bytes{},gate_off{},gate_bytes{},up_off{},up_bytes{},down_off{},down_bytes{}; uint8_t reserved[32]{}; };
static_assert(sizeof(QlothHeader)==128 && sizeof(QlothTensorEntry)==128 && sizeof(QlothExpertEntry)==128);
inline bool valid_utf8(const uint8_t* p,size_t n) {
 for(size_t i=0;i<n;) { uint8_t c=p[i++]; if(!c) return false; if(c<128) continue; unsigned k; uint32_t x,min;
  if(c>=0xc2 && c<=0xdf) {k=1;x=c&31;min=0x80;} else if(c>=0xe0 && c<=0xef) {k=2;x=c&15;min=0x800;} else if(c>=0xf0 && c<=0xf4) {k=3;x=c&7;min=0x10000;} else return false;
  if(k>n-i) return false;
  for(unsigned j=0;j<k;++j) {c=p[i++];if((c&0xc0)!=0x80) return false;x=(x<<6)|(c&63);} if(x<min || x>0x10ffff || (x>=0xd800 && x<=0xdfff)) return false;
 } return true;
}
struct ExpertViews { std::span<const uint8_t> gate,up,down; };
struct QlothFile {
 QlothHeader header{}; std::string meta_json; std::vector<QlothTensorEntry> tensors; std::vector<QlothExpertEntry> experts; std::filesystem::path path;
 static std::vector<uint8_t> read(std::ifstream& f,uint64_t off,uint64_t n) {
  if(n>std::numeric_limits<size_t>::max() || n>uint64_t(std::numeric_limits<std::streamsize>::max()) || off>uint64_t(std::numeric_limits<std::streamoff>::max())) throw FormatError("read too large");
  std::vector<uint8_t> b(static_cast<size_t>(n)); f.seekg(static_cast<std::streamoff>(off)); if(!f || (n && !f.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(n)))) throw FormatError("short read"); return b;
 }
 static QlothFile open(const std::filesystem::path& path) {
  std::ifstream f(path,std::ios::binary|std::ios::ate); if(!f) throw FormatError("cannot open file"); auto end=f.tellg(); if(end<0 || end<128) throw FormatError("short header"); uint64_t size=static_cast<uint64_t>(end); auto b=read(f,0,128); const auto* p=b.data(); QlothFile out; out.path=path; auto& h=out.header;
  std::memcpy(h.magic,p,8); h.version=u32(p+8);h.packing_revision=u32(p+12);h.flags=u32(p+16);h.header_size=u32(p+20);h.tensor_entry_size=u32(p+24);h.expert_entry_size=u32(p+28);
  h.file_size=u64(p+32);h.meta_json_offset=u64(p+40);h.meta_json_size=u64(p+48);h.tensor_table_offset=u64(p+56);h.tensor_count=u64(p+64);h.expert_table_offset=u64(p+72);h.expert_count=u64(p+80);h.payload_offset=u64(p+88);h.payload_size=u64(p+96);
  if(std::memcmp(p,QLOTH_MAGIC,8)||h.version!=2||h.packing_revision!=1||h.header_size!=128||h.tensor_entry_size!=128||h.expert_entry_size!=128||!zero(p+104,24)||(h.flags&~31u)||h.file_size!=size) throw FormatError("invalid header");
  auto te=checked_add(h.tensor_table_offset,checked_mul(h.tensor_count,128)); auto ee=h.expert_count?checked_add(h.expert_table_offset,checked_mul(h.expert_count,128)):te;
  if(h.meta_json_offset!=128||!h.meta_json_size||checked_add(128,h.meta_json_size)>h.tensor_table_offset||h.tensor_table_offset%64||(h.expert_count?(h.expert_table_offset%64||h.expert_table_offset<te):h.expert_table_offset!=0)||h.payload_offset%256||ee>h.payload_offset||checked_add(h.payload_offset,h.payload_size)!=size) throw FormatError("invalid regions");
  auto meta=read(f,128,h.meta_json_size); if(!valid_utf8(meta.data(),meta.size())) throw FormatError("invalid metadata"); out.meta_json.assign(meta.begin(),meta.end());
  auto tb=read(f,h.tensor_table_offset,checked_mul(h.tensor_count,128)); auto eb=read(f,h.expert_table_offset,checked_mul(h.expert_count,128));
  std::vector<std::pair<uint64_t,uint64_t>> ranges; bool has_w=false,has_gg=false; std::vector<std::string> names;
  for(uint64_t i=0;i<h.tensor_count;++i) { p=tb.data()+i*128; QlothTensorEntry t; std::memcpy(t.name,p,64); auto nul=static_cast<const uint8_t*>(std::memchr(p,0,64));
   if(!nul||nul==p||!zero(nul,64-(nul-p))||!valid_utf8(p,nul-p)) throw FormatError("invalid name");
   std::string name(t.name); if(std::find(names.begin(),names.end(),name)!=names.end()) throw FormatError("duplicate name"); names.push_back(name);
   t.dtype=u32(p+64);t.ndim=u32(p+68);for(unsigned j=0;j<4;++j)t.shape[j]=u32(p+72+4*j);t.group_size=u32(p+88);t.padded_cols=u32(p+92);t.offset=u64(p+96);t.nbytes=u64(p+104);t.aux=u32(p+112);
   if(!zero(p+116,12)||!t.ndim||t.ndim>4) throw FormatError("invalid tensor entry");
   uint64_t count=1; for(unsigned j=0;j<4;++j) {if(j<t.ndim) {if(!t.shape[j]) throw FormatError("empty shape");count=checked_mul(count,t.shape[j]);} else if(t.shape[j]) throw FormatError("invalid shape");}
   auto cols=t.shape[t.ndim-1]; uint64_t n=0,padded=cols;
   if(t.dtype==3) { if(t.ndim!=2||t.aux) throw FormatError("invalid quant tensor"); n=w4a16_nbytes(t.shape[0],cols,t.group_size);padded=align_up(cols,t.group_size);has_w=true; }
   else if(t.dtype==4) { if(t.group_size!=256||cols%256||(t.aux!=16&&t.aux!=17&&t.aux!=22)) throw FormatError("invalid GGML"); n=checked_mul(count/256,t.aux==16?66:t.aux==17?74:82);has_gg=true; }
   else {if(t.dtype>2||t.group_size||t.aux) throw FormatError("invalid dtype");n=checked_mul(count,t.dtype==0?4:2);}
   if(t.padded_cols!=padded||t.nbytes!=n||t.offset%256||t.offset<h.payload_offset||checked_add(t.offset,n)>size) throw FormatError("invalid tensor range");
   ranges.emplace_back(t.offset,t.offset+n);out.tensors.push_back(t);
  }
  for(uint64_t i=0;i<h.expert_count;++i) {p=eb.data()+i*128; QlothExpertEntry e; e.layer_id=u32(p);e.expert_id=u32(p+4);e.dtype=u32(p+8);e.group_size=u32(p+12);e.hidden=u32(p+16);e.ffn=u32(p+20);e.hidden_padded=u32(p+24);e.ffn_padded=u32(p+28);e.extent_offset=u64(p+32);e.extent_bytes=u64(p+40);e.gate_off=u64(p+48);e.gate_bytes=u64(p+56);e.up_off=u64(p+64);e.up_bytes=u64(p+72);e.down_off=u64(p+80);e.down_bytes=u64(p+88);
   auto gb=w4a16_nbytes(e.ffn,e.hidden,e.group_size),db=w4a16_nbytes(e.hidden,e.ffn,e.group_size),uo=align_up(gb,256),dof=align_up(checked_add(uo,gb),256),extent=checked_add(dof,db);
   if(!zero(p+96,32)||e.dtype!=3||e.hidden_padded!=align_up(e.hidden,e.group_size)||e.ffn_padded!=align_up(e.ffn,e.group_size)||e.gate_off||e.gate_bytes!=gb||e.up_off!=uo||e.up_bytes!=gb||e.down_off!=dof||e.down_bytes!=db||e.extent_bytes!=extent||e.extent_offset%256||e.extent_offset<h.payload_offset||checked_add(e.extent_offset,extent)>size) throw FormatError("invalid expert");
   if(!out.experts.empty() && std::tie(e.layer_id,e.expert_id)<=std::tie(out.experts.back().layer_id,out.experts.back().expert_id)) throw FormatError("unsorted experts");
   ranges.emplace_back(e.extent_offset,e.extent_offset+extent);out.experts.push_back(e);has_w=true;
  }
  std::sort(ranges.begin(),ranges.end());for(size_t i=1;i<ranges.size();++i) if(ranges[i].first<ranges[i-1].second) throw FormatError("overlapping payload");
  auto check_gap=[&](uint64_t start,uint64_t endpos) { while(start<endpos) { auto n=std::min<uint64_t>(endpos-start,65536); auto part=read(f,start,n); if(!zero(part.data(),part.size())) throw FormatError("nonzero gap"); start+=n; } };
  check_gap(checked_add(128,h.meta_json_size),h.tensor_table_offset); check_gap(te,h.expert_count?h.expert_table_offset:h.payload_offset); if(h.expert_count) check_gap(ee,h.payload_offset);
  uint64_t cursor=h.payload_offset; for(auto range:ranges) {check_gap(cursor,range.first); cursor=range.second;} check_gap(cursor,size);
  for(const auto& e:out.experts) {check_gap(e.extent_offset+e.gate_bytes,e.extent_offset+e.up_off);check_gap(e.extent_offset+e.up_off+e.up_bytes,e.extent_offset+e.down_off);}
  auto validate_w4=[&](uint64_t off,uint32_t rows,uint32_t cols,uint32_t group) {
   auto padded=align_up(cols,group),pb=uint64_t(rows)*padded/2,so=align_up(pb,64),sb=uint64_t(rows)*(padded/group)*2,zo=so+align_up(sb,64);
   check_gap(off+pb,off+so);check_gap(off+so+sb,off+zo);
   if(cols!=padded) for(uint64_t row=0;row<rows;++row) {auto tail=read(f,off+row*padded/2+cols/2,(padded+1)/2-cols/2);if((cols%2 && (tail[0]&0xf0))||!zero(tail.data()+(cols%2),tail.size()-(cols%2))) throw FormatError("nonzero quant tail");}
  };
  for(const auto& t:out.tensors) if(t.dtype==3) validate_w4(t.offset,t.shape[0],t.shape[1],t.group_size);
  for(const auto& e:out.experts) {validate_w4(e.extent_offset+e.gate_off,e.ffn,e.hidden,e.group_size);validate_w4(e.extent_offset+e.up_off,e.ffn,e.hidden,e.group_size);validate_w4(e.extent_offset+e.down_off,e.hidden,e.ffn,e.group_size);}
  uint32_t expected=(h.expert_count?2u:0u)|(has_w?4u:0u)|(has_gg?16u:0u); if((h.flags&22u)!=expected) throw FormatError("incorrect flags"); return out;
 }
 const QlothTensorEntry* find_tensor(const std::string& name) const { for(const auto& t:tensors) if(name==t.name) return &t; return nullptr; }
 std::vector<uint8_t> read_tensor_bytes(const QlothTensorEntry& e) const {std::ifstream f(path,std::ios::binary);if(!f)throw FormatError("cannot open file");return read(f,e.offset,e.nbytes);}
 std::vector<uint8_t> read_expert_extent(const QlothExpertEntry& e) const {std::ifstream f(path,std::ios::binary);if(!f)throw FormatError("cannot open file");return read(f,e.extent_offset,e.extent_bytes);}
 static ExpertViews expert_views(const QlothExpertEntry& e,std::span<const uint8_t> extent) { if(extent.size()!=e.extent_bytes) throw FormatError("invalid expert extent");return {extent.subspan(e.gate_off,e.gate_bytes),extent.subspan(e.up_off,e.up_bytes),extent.subspan(e.down_off,e.down_bytes)}; }
};
} // namespace qloth::v2
