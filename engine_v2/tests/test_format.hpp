#pragma once
#include "qloth_test.hpp"
#include "qloth_format.hpp"
#include <fstream>
#include <iterator>
using namespace qloth::v2;
QTEST(format_fixture) {
 auto base=qloth::test::tests_dir()/"fixtures";auto file=QlothFile::open(base/"tiny.qloth");QCHECK(file.header.version==2);QCHECK(file.header.packing_revision==1);QCHECK(file.header.flags==6);QCHECK(file.experts.size()==4);QCHECK(file.experts[0].layer_id==2);QCHECK(file.experts[0].expert_id==3);QCHECK(file.experts[0].extent_offset%256==0);auto ex=file.read_expert_extent(file.experts[0]);auto views=QlothFile::expert_views(file.experts[0],ex);QCHECK(views.gate.size()==file.experts[0].gate_bytes);QCHECK(file.meta_json.find("packing_revision")!=std::string::npos);auto t=file.find_tensor("fixture");QCHECK(t);QCHECK(t->offset%256==0);auto b=file.read_tensor_bytes(*t);auto out=dequantize_w4a16(b.data(),b.size(),2,65,64);
 std::ifstream f(base/"dequant.f32",std::ios::binary);std::vector<uint8_t> golden((std::istreambuf_iterator<char>(f)),{});QCHECK(golden.size()==out.size()*4);for(size_t i=0;i<out.size();++i) QCHECK_NEAR(out[i],std::bit_cast<float>(u32(golden.data()+4*i)),1e-6);
 std::ifstream orig(base/"original.f32",std::ios::binary);std::vector<uint8_t> original((std::istreambuf_iterator<char>(orig)),{});QCHECK(original.size()==out.size()*4);for(size_t i=0;i<out.size();++i) {auto si=((i/65)*2+(i%65)/64)*2;auto scale=half_to_float(uint16_t(b[128+si])|(uint16_t(b[129+si])<<8));auto row=i/65, start=(i%65/64)*64, end=std::min<size_t>(start+64,65); float lo=std::numeric_limits<float>::infinity(); for(size_t col=start;col<end;++col) lo=std::min(lo,std::bit_cast<float>(u32(original.data()+4*(row*65+col)))); auto zero=half_to_float(uint16_t(b[192+si])|(uint16_t(b[193+si])<<8)); QCHECK_NEAR(out[i],std::bit_cast<float>(u32(original.data()+4*i)),scale/2+std::abs(zero-lo)+1e-6);}
 for(const auto& tensor:file.tensors) if(std::string(tensor.name)!="fixture") { auto bytes=file.read_tensor_bytes(tensor); auto values=dequantize_w4a16(bytes.data(),bytes.size(),tensor.shape[0],tensor.shape[1],tensor.group_size); for(auto value:values) QCHECK_NEAR(value,0.25f,1e-6); }
 for(const auto& expert:file.experts) { auto extent=file.read_expert_extent(expert); auto parts=QlothFile::expert_views(expert,extent); for(auto part:{parts.gate,parts.up,parts.down}) { bool downpart=part.data()==parts.down.data(); auto values=dequantize_w4a16(part.data(),part.size(),downpart?expert.hidden:expert.ffn,downpart?expert.ffn:expert.hidden,expert.group_size); for(float value:values) QCHECK_NEAR(value,downpart?-0.5f:0.25f,1e-6); } }
 b[32]|=0xf0;QCHECK_THROWS(dequantize_w4a16(b.data(),b.size(),2,65,64),FormatError);
}
QTEST(format_reject_mutations) {
 auto src=qloth::test::tests_dir()/"fixtures"/"tiny.qloth";std::ifstream f(src,std::ios::binary);std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),{});auto tt=u64(bytes.data()+56);
 auto path=std::filesystem::temp_directory_path()/"qloth_wp1_bad.qloth";
 struct Cleanup {std::filesystem::path p;~Cleanup(){std::error_code ec;std::filesystem::remove(p,ec);}} cleanup{path};
 auto bad=[&](size_t off,uint8_t v){auto b=bytes;b.at(off)=v;std::ofstream o(path,std::ios::binary);o.write(reinterpret_cast<const char*>(b.data()),b.size());o.close();QCHECK_THROWS(QlothFile::open(path),FormatError);};
 for(auto off:{size_t(0),size_t(8),size_t(12),size_t(20),size_t(24),size_t(28),size_t(32),size_t(104)}) bad(off,0xff);
 bad(16,0x80);bad(16,0);bad(56,1);bad(64,255);bad(tt,0);bad(tt+63,1);bad(tt+64,99);bad(tt+68,0);bad(tt+68,5);bad(tt+88,1);bad(tt+92,1);bad(tt+96,1);bad(tt+104,1);bad(tt+112,1);bad(tt+116,1);auto et=u64(bytes.data()+72);bad(16,2);bad(16,4);bad(et+8,0);bad(et+12,1);bad(et+32,1);bad(et+96,1);
 auto reject=[&](const std::vector<uint8_t>& b){std::ofstream o(path,std::ios::binary);o.write(reinterpret_cast<const char*>(b.data()),b.size());o.close();QCHECK_THROWS(QlothFile::open(path),FormatError);};
 auto put64=[](std::vector<uint8_t>& b,size_t off,uint64_t value){for(unsigned i=0;i<8;++i)b.at(off+i)=uint8_t(value>>(8*i));};
 {auto b=bytes;std::copy_n(b.begin()+tt,64,b.begin()+tt+128);reject(b);}
 {auto b=bytes;put64(b,tt+128+96,u64(b.data()+tt+96));reject(b);}
 {auto b=bytes;put64(b,tt+96,u64(b.data()+et+32));reject(b);}
 {auto b=bytes;put64(b,tt+96,u64(b.data()+tt+96)+1);reject(b);}
 {auto b=bytes;put64(b,tt+96,b.size());reject(b);}
 {auto b=bytes;std::copy_n(b.begin()+et,8,b.begin()+et+128);reject(b);}
 {auto b=bytes;std::fill_n(b.begin()+et+128,8,0);reject(b);}
 for(auto off:{size_t(64),size_t(80)}) {auto b=bytes;put64(b,off,UINT64_MAX);reject(b); b=bytes;put64(b,off,1000);reject(b);}
 {auto b=bytes;put64(b,56,tt+1);reject(b);}
 {auto b=bytes;b.at(u64(b.data()+40)+u64(b.data()+48))=1;reject(b);}
 {auto b=bytes;b.at(u64(b.data()+tt+96)+32)|=0xf0;reject(b);}
 {auto b=bytes;b.push_back(0);reject(b);}
 {std::ofstream o(path,std::ios::binary);o.write(reinterpret_cast<const char*>(bytes.data()),127);} QCHECK_THROWS(QlothFile::open(path),FormatError);
}
