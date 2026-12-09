#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include <map>
#include <vector>
#include <iostream>
using namespace hbf_eventlab;
std::map<uint64_t,uint64_t> check(bool lazy){
 Geometry geo{16,1,16,256,512,0};StaticDeviceDescription desc(geo,{4096,8,false,true},{4096,Tick{100000000},geo.block_group_dlus()});EventQueue e;ExecutionConfiguration ec;ec.core_bytes_per_ns=188;ec.media_timing.sense=Tick{20000000};ec.ucie.accounting=LinkAccounting::PayloadV3;ec.ucie.speed_grade=UcieSpeedGrade::Grade3;ec.read_dispatch.wait=Tick{0};DeviceDriver d(desc,ec,e);RoundRobinInterleaver map(GlobalByteAddress{0},16,geo.channel_bytes(),4096);HostConfiguration hc;hc.max_logical_fragments=0;hc.max_resident_fragments=65536;HostDriver h(d,e,map,hc);
 std::vector<uint64_t>ps;for(int i=0;i<64;i++)ps.push_back((i*7919ull+10000)%3333334);
 auto image=[&](uint64_t p){PageData data;for(uint64_t j=0;j<64;j++)data[j]=token_for(1,GlobalByteAddress{p*4096+j*64});d.import_initial_page(map.map(GlobalByteAddress{p*4096}),data);};
 if(!lazy)for(auto p:ps)image(p);
 std::map<uint64_t,uint64_t>times;int next=0;
 auto submit=[&]{for(int j=0;j<8&&next<64;j++){int i=next++;if(lazy)image(ps[i]);GlobalRequest r{GlobalRequestId{uint64_t(i+1)},Op::Read,GlobalByteAddress{ps[i]*4096},4096};r.expected_content=1;r.not_before=Tick{e.now().value+1};r.offered_at=e.now();if(h.try_submit(r).disposition!=InputDisposition::Registered)throw std::runtime_error("submit failed");}};
 h.set_completion_handler([&](const GlobalCompletion&r){if(r.result.state!=LogicalResult::Success)throw std::runtime_error("token fail");times[r.result.id.value]=e.now().value;if(times.size()%8==0)submit();});h.start_incremental();submit();while(e.run_next()){}if(times.size()!=64||!h.workload_success())throw std::runtime_error("not complete");bool reject=false;try{image(ps[0]);}catch(const std::logic_error&){reject=true;}if(!reject)throw std::runtime_error("duplicate import accepted");return times;
}
int main(){try{if(check(false)!=check(true))throw std::runtime_error("eager/lazy timing mismatch");std::cout<<"PASS 64 pages, 8 sequential groups, eager/lazy all completion clocks identical; duplicate import rejected\n";}catch(std::exception&e){std::cerr<<e.what()<<"\n";return 2;}}
