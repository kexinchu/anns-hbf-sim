// Resident C diagnostic only: empirical GPU envelope + existing uncalibrated HBM.
// Never labels the HBM parameters as A6000 GDDR6 calibration.
#include "online_hbm.hpp"
#include <queue>
#include <iostream>
#include <sstream>
#include <functional>
#include <vector>
#include <stdexcept>
using U=std::uint64_t;
struct E {U at,seq;std::function<void()> f;};
struct Later {bool operator()(const E&a,const E&b)const{return a.at!=b.at?a.at>b.at:a.seq>b.seq;}};
int main(int argc,char**argv){try{
 bool serial=argc==2&&std::string(argv[1])=="--serial-stages-v2";
 if(argc!=1&&!serial)throw std::runtime_error("unknown model version");
 std::priority_queue<E,std::vector<E>,Later> events;U now=0,seq=0,bursts=0,physical=0,ops=0;
 hbfsim::physical::hbm::HbmConfig cfg;cfg.capacity_bytes=1ull<<30;cfg.refresh_enabled=false;
 OnlineHbm memory(cfg,4096,[&](U t,std::function<void()> f){if(t<now)throw std::runtime_error("backwards event");events.push({t,seq++,std::move(f)});},[&](U,U,U,U bytes){++bursts;physical+=bytes;});
 std::cout<<(serial?"READY resident-c-serial-payload-v2\n":"READY resident-c-hbm-assumption-v1\n")<<std::flush;
 std::string line;
 while(std::getline(std::cin,line)){
  if(line=="QUIT")break;
  if(serial&&line.rfind("COMPUTE ",0)==0){
   std::istringstream c(line.substr(8));U duration;std::string extra;
   if(!(c>>duration)||duration>1000000000000ull||(c>>extra))throw std::runtime_error("invalid compute stage");
   U start=now;now+=duration;std::cout<<"STEP "<<start<<' '<<now<<'\n'<<std::flush;continue;
  }
  std::istringstream in(line);U gpu,bytes,n; if(!(in>>gpu>>bytes>>n)||gpu>1000000000000ull||!n||n>128||(bytes!=128&&bytes!=512))throw std::runtime_error("invalid operation");
  std::vector<U> addresses(n);for(auto&v:addresses)if(!(in>>v))throw std::runtime_error("missing address");std::string extra;if(in>>extra)throw std::runtime_error("extra input");
  U start=now+1,finished=0,memory_end=start,before=bursts,oldphysical=physical;
  for(U addr:addresses)if(!memory.submit(start,false,addr,bytes,[&](U,U t){++finished;memory_end=std::max(memory_end,t);}))throw std::runtime_error("admission failure");
  while(!events.empty()){auto e=events.top();events.pop();now=e.at;e.f();}
  if(finished!=n||memory.resident_bursts())throw std::runtime_error("incomplete memory");
  now=serial?memory_end+gpu:std::max(memory_end,start+gpu);
  std::cout<<"DONE "<<++ops<<' '<<start<<' '<<memory_end<<' '<<now<<' '<<bursts-before<<' '<<physical-oldphysical<<'\n'<<std::flush;
 }
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
