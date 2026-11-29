#include "physical/hbm/hbm_device.hpp"
#include <cmath>
#include <iostream>
#include <iomanip>
using namespace hbfsim::physical;
using namespace hbfsim::physical::hbm;
void check(bool x){if(!x)throw std::runtime_error("same-bank refresh scope mismatch");}
int main(){try{
 HbmConfig cfg;cfg.refresh_enabled=true;cfg.same_bank_refresh=true;cfg.replicate_symmetric_pseudo_channels=false;
 std::cout<<std::setprecision(17);unsigned cases=0,discriminating=0;
 // Frozen defaults yield four refreshes per 3900ns period at 975ns offsets.
 // Closed banks: no PRE gate or prior bus contention. Each fixture is fresh.
 for(unsigned phase=0;phase<4;++phase)for(unsigned bank=0;bank<4;++bank)for(unsigned group:{0u,3u}){
  HbmDevice d(cfg);HbmAddress location{};location.bank_group=group;location.bank=bank;
  const auto addr=d.encode(location);const double arrival=3900.+975.*phase;
  const double expected=arrival+30.+(bank==phase?160.:0.);
  auto req=PhysicalRequest{.id="same-bank",.tier=Tier::HBM,.op=Op::Read,.arrival_ns=arrival,.addr=addr,.bytes=cfg.burst_bytes()};
  auto result=d.issue(req);check(std::abs(result.finish_ns-expected)<1e-8);check(d.stats().refresh_count==phase+1);
  HbmConfig off=cfg;off.refresh_enabled=false;HbmDevice control(off);auto baseline=control.issue(req);
  check(std::abs(baseline.finish_ns-(arrival+30.))<1e-8);
  if(bank==phase){check(result.finish_ns>baseline.finish_ns);++discriminating;}
  else check(result.finish_ns==baseline.finish_ns);
  std::cout<<phase<<" "<<group<<" "<<bank<<" "<<arrival<<" "<<expected<<" "<<result.finish_ns<<"\n";++cases;
 }
 check(cases==32&&discriminating==8);
 std::cout<<"PASS 32 fresh closed-bank cases: 8 targeted, 24 unaffected; two bank groups; disabled controls\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
