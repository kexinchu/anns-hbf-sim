#include "physical/hbm/hbm_device.hpp"
#include "online_hbm.hpp"
#include "bank_adapter.hpp"
#include <iostream>
#include <iomanip>
#include <queue>
using namespace hbfsim::physical;
using namespace hbfsim::physical::hbm;
using U=std::uint64_t;
void check(bool v){if(!v)throw std::runtime_error("refresh contract");}
int main(){try{
 std::cout<<std::setprecision(17);
 HbmConfig c;c.replicate_symmetric_pseudo_channels=false;c.refresh_enabled=true;
 const double tick=double(c.data_rate_per_command_clock)/c.pin_rate_Gbps;
 auto round=[&](double n){return std::ceil(n/tick)*tick;};
 const double cold=round(c.tRCDRD_ns)+round(c.tCL_ns)+round(c.burst_duration_ns());
 unsigned cases=0;
 for(double arrival:{0.,3899.375,3900.,4200.,4250.,7800.}){
  HbmDevice d(c);auto request=PhysicalRequest{.id="refresh",.tier=Tier::HBM,.op=Op::Read,.arrival_ns=arrival,.addr=0,.bytes=c.burst_bytes()};
  // Independent cold/closed-bank periodic window formula, not general scheduling.
  const U periods=U(std::floor(arrival/3900.));
  const double expected=std::max(arrival,periods?periods*3900.+350.:0.)+cold;
  auto result=d.issue(request);check(std::abs(result.finish_ns-expected)<1e-8);check(d.stats().refresh_count==periods);
  HbmConfig off=c;off.refresh_enabled=false;HbmDevice control(off);auto no=control.issue(request);
  check(std::abs(no.finish_ns-(arrival+cold))<1e-8);
  if(arrival==3900.||arrival==4200.||arrival==7800.)check(no.finish_ns<result.finish_ns);
  struct E{U t,id;std::function<void()> f;};auto cmp=[](const E&a,const E&b){return std::tie(a.t,a.id)>std::tie(b.t,b.id);};std::priority_queue<E,std::vector<E>,decltype(cmp)> q(cmp);U seq=0,done=0,now=U(arrival*1000);
  OnlineHbm online(c,8,[&](U t,std::function<void()> f){check(t>=now);q.push({t,seq++,f});},[](U,U,U,U){});
  check(online.submit(now,false,0,c.burst_bytes(),[&](U a,U e){check(a==U(arrival*1000)&&e==now&&e==U(std::ceil(expected*1000)));++done;}));
  while(!q.empty()){auto e=q.top();q.pop();now=e.t;e.f();}check(done==1&&!online.resident_bursts());
  std::cout<<arrival<<" "<<expected<<" "<<result.finish_ns<<" "<<no.finish_ns<<" "<<periods<<"\n";++cases;
 }
 unsigned open_cases=0;
 for(bool write:{false,true})for(double first:{0.,3850.,3890.}){
  HbmDevice d(c);
  auto initial=d.issue(PhysicalRequest{.id="open",.tier=Tier::HBM,.op=write?Op::Write:Op::Read,.arrival_ns=first,.addr=0,.bytes=c.burst_bytes()});
  const double column=first+round(write?c.tRCDWR_ns:c.tRCDRD_ns);
  const double end=column+round(write?c.tCWL_ns:c.tCL_ns)+round(c.burst_duration_ns());
  check(std::abs(initial.finish_ns-end)<1e-8);
  const double pre=std::max(first+round(c.tRAS_ns),write?end+round(c.tWR_ns):column+round(c.tRTP_ns));
  const double expected=std::max(3900.,pre)+round(c.tRP_ns)+round(c.tRFC_ns)+cold;
  auto result=d.issue(PhysicalRequest{.id="after",.tier=Tier::HBM,.op=Op::Read,.arrival_ns=3900.,.addr=0,.bytes=c.burst_bytes()});
  check(std::abs(result.finish_ns-expected)<1e-8);check(d.stats().refresh_count==1);
  check(result.finish_ns>3900.+350.+cold); // Closed-bank oracle must fail here.
  std::cout<<"open "<<write<<" "<<first<<" "<<pre<<" "<<expected<<" "<<result.finish_ns<<"\n";++open_cases;
 }
 check(open_cases==6);
 unsigned rejected=0;for(bool same:{false,true}){c.same_bank_refresh=same;try{BankAdapter b(c,8,[](U,std::function<void()>){},[](U,U,U,U){});}catch(const std::invalid_argument&){++rejected;}}
 check(cases==6&&rejected==2);std::cout<<"PASS six open-row/write-recovery and six closed-bank boundary cases through donor and online adapter; two unsupported synthetic configurations rejected\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
