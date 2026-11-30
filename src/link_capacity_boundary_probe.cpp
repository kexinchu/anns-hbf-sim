// Service-equivalent accounting diagnostics; NOT a wire/flit implementation.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include <iostream>
#include "strict_decimal.hpp"
using namespace hbf_eventlab;
int main(int argc,char**argv){try{
 if(argc!=1&&argc!=2)throw std::invalid_argument("expected optional case index 0..11");
 const int selected=argc==2?static_cast<int>(strict_decimal(argv[1],11)):-1;
 int case_index=0;
 for(bool v3:{false,true})for(unsigned fixed:{10000u,100000u})for(int offset:{-1,0,1}){
 if(selected>=0&&case_index++!=selected)continue;
 const unsigned serial=v3?681:852;
 const unsigned threshold=(serial+fixed+serial-1)/serial;
 const unsigned slots=threshold+offset;
 const unsigned grade=2,control=16;
 Geometry g{2,1,2,4,2,1};StaticDeviceDescription desc(g,{256,8,false,true},{256,Tick{100000000},g.block_group_dlus()});EventQueue e;ExecutionConfiguration cfg;cfg.buffers.egress={slots,64*slots};cfg.ucie.accounting=v3?LinkAccounting::PayloadV3:LinkAccounting::ServiceV2;cfg.ucie.speed_grade=UcieSpeedGrade(grade);cfg.ucie.overhead.response_control_bytes=control;cfg.ucie.overhead.request_fixed_latency=Tick{0};cfg.ucie.overhead.response_fixed_latency=Tick{fixed};cfg.read_dispatch.wait=Tick{0};
 DeviceDriver d(desc,cfg,e);RoundRobinInterleaver map(GlobalByteAddress{0},2,g.channel_bytes(),4096);HostConfiguration hc;hc.writes=WriteCommandMode::Burst4096;HostDriver h(d,e,map,hc);h.start_incremental();h.submit({GlobalRequest{GlobalRequestId{1},Op::Write,GlobalByteAddress{0},8192,7}});e.run();
 GlobalRequest warm{GlobalRequestId{2},Op::Read,GlobalByteAddress{0},8192,0};warm.not_before=e.now();warm.expected_content=7;h.submit(warm);e.run();if(!h.workload_success())throw std::runtime_error("warmup failed");
 auto start=e.now().value;std::cout<<"{\"kind\":\"case\",\"grade\":"<<grade<<",\"response_control\":"<<control<<",\"fixed_ps\":"<<fixed<<",\"slots\":"<<slots<<",\"v3\":"<<v3<<"}\n";
 d.set_trace([&](const DeviceTrace&t){std::cout<<"{\"kind\":\"event\",\"action\":\""<<t.action<<"\",\"id\":"<<t.identity<<",\"channel\":"<<t.channel<<",\"ps\":"<<t.at.value-start<<"}\n";});
 for(unsigned i=0;i<8;++i){GlobalRequest read{GlobalRequestId{100+i},Op::Read,GlobalByteAddress{0},8192,0};read.not_before=e.now();read.expected_content=7;h.submit(read);}e.run();if(!h.workload_success()||!d.activity().drained()||!h.activity().drained())throw std::runtime_error("read failed or leaked");std::cout<<"{\"kind\":\"done\",\"elapsed_ps\":"<<e.now().value-start<<"}\n";
 }
}catch(const std::exception&ex){std::cerr<<ex.what()<<'\n';return 1;}}
