#include "haven_payload.hpp"
#include <iostream>
#include <iomanip>
#include <cstdint>
// Text transports exact binary32 bit patterns. Native bytes are sidecar-only.
float read_float(){std::string token;if(!(std::cin>>token)||token.size()!=8||token.find_first_not_of("0123456789abcdefABCDEF")!=std::string::npos)throw std::invalid_argument("float bits");std::uint32_t bits=std::stoul(token,nullptr,16);float f;static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);std::memcpy(&f,&bits,4);return f;}
int main(){try{
 unsigned n;if(!(std::cin>>n)||!n||n>1024)throw std::invalid_argument("candidate count");
 std::vector<double> query;for(unsigned x=0;x<768;++x)query.push_back(read_float());
 std::vector<unsigned char> data(1024*768*4);std::vector<unsigned> ids;
 for(unsigned i=0;i<n;++i){unsigned id;if(!(std::cin>>id)||id>=1024)throw std::invalid_argument("candidate id");ids.push_back(id);for(unsigned x=0;x<768;++x){float f=read_float();std::memcpy(data.data()+(id*768+x)*4,&f,4);}}
 std::string extra;if(std::cin>>extra)throw std::invalid_argument("trailing data");
 HavenPayload p(768,4,{ids},query,data);auto pages=p.pages();for(auto page:pages[0])p.deliver(0,page);p.compute(0);
 std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10);
 for(auto [score,id]:p.scores[0])std::cout<<"score "<<id<<' '<<score<<'\n';
 p.select(0);for(auto [score,id]:p.scores[0])std::cout<<"top "<<id<<' '<<score<<'\n';p.release(0);if(!p.drained())throw std::runtime_error("not drained");
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
