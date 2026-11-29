#pragma once
#include <fstream>
#include <cstdint>
#include "haven_payload.hpp"
// Version 1 file input: exactly 1024 packed vectors and one packed query, or one per job with explicit opt-in.
// uint8 or IEEE binary32 little endian; native bytes only inside the sidecar.
inline std::vector<unsigned char> haven_read_exact(const char* path,std::size_t count){
 std::ifstream in(path,std::ios::binary);if(!in)throw std::invalid_argument("input file unavailable");
 std::vector<unsigned char> bytes(count);in.read(reinterpret_cast<char*>(bytes.data()),count);
 if(in.gcount()!=static_cast<std::streamsize>(count)||in.peek()!=std::char_traits<char>::eof())throw std::invalid_argument("input file length");
 return bytes;
}
inline float haven_decode_f32(const unsigned char* p){
 static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559);
 std::uint32_t bits=std::uint32_t(p[0])|(std::uint32_t(p[1])<<8)|(std::uint32_t(p[2])<<16)|(std::uint32_t(p[3])<<24);
 float f;std::memcpy(&f,&bits,4);return f;
}
inline std::pair<std::vector<double>,std::vector<unsigned char>> haven_load(unsigned dim,unsigned element,const char* data_path,const char* query_path,unsigned queries=1){
 if(!queries||queries>32)throw std::invalid_argument("query count");
 auto data=haven_read_exact(data_path,1024*dim*element);auto raw_query=haven_read_exact(query_path,queries*dim*element);
 std::vector<double> query;for(unsigned x=0;x<queries*dim;++x)query.push_back(element==1?double(raw_query[x]):double(haven_decode_f32(raw_query.data()+4*x)));
 if(element==4)for(unsigned x=0;x<1024*dim;++x){float f=haven_decode_f32(data.data()+4*x);std::memcpy(data.data()+4*x,&f,4);}
 return {std::move(query),std::move(data)};
}
