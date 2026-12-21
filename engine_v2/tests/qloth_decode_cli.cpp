#include "qloth_format.hpp"
#include <bit>
#include <iostream>
using namespace qloth::v2;
int main(int argc,char** argv) {
 try {
  if(argc!=3 && argc!=6) throw FormatError("usage: FILE TENSOR or FILE --expert L E part");
  auto file=QlothFile::open(argv[1]); std::vector<float> decoded;
  if(argc==3) {auto t=file.find_tensor(argv[2]);if(!t||t->dtype!=3)throw FormatError("missing W4A16 tensor");auto b=file.read_tensor_bytes(*t);decoded=dequantize_w4a16(b.data(),b.size(),t->shape[0],t->shape[1],t->group_size);}
  else {if(std::string(argv[2])!="--expert")throw FormatError("invalid arguments");auto l=std::stoul(argv[3]),id=std::stoul(argv[4]); auto it=std::find_if(file.experts.begin(),file.experts.end(),[&](const auto& e){return e.layer_id==l&&e.expert_id==id;});if(it==file.experts.end())throw FormatError("missing expert");auto b=file.read_expert_extent(*it);auto v=QlothFile::expert_views(*it,b);std::string part=argv[5];auto s=part=="gate"?v.gate:part=="up"?v.up:part=="down"?v.down:std::span<const uint8_t>{};if(s.empty())throw FormatError("invalid part");decoded=dequantize_w4a16(s.data(),s.size(),part=="down"?it->hidden:it->ffn,part=="down"?it->ffn:it->hidden,it->group_size);}
  for(float x:decoded) {auto u=std::bit_cast<uint32_t>(x);char b[4]={char(u),char(u>>8),char(u>>16),char(u>>24)};std::cout.write(b,4);} if(!std::cout) throw FormatError("write failed");return 0;
 } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 2;}
}
