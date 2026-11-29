// Reset/power-loss races in the complete pressured read path; synthetic timing.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include <iostream>
using namespace hbf_eventlab;
int main(){try{for(bool v3:{false,true})for(bool sensing:{false,true})for(bool power:{false,true}){unsigned slots=1;bool fired=false;unsigned recovered=0;
 Geometry g{1,1,1,4,2,1};StaticDeviceDescription desc(g,{256,8,false,true},{256,Tick{100000000},g.block_group_dlus()});EventQueue e;ExecutionConfiguration cfg;cfg.media_timing.sense=Tick{2720000};cfg.ucie.accounting=v3?LinkAccounting::PayloadV3:LinkAccounting::ServiceV2;cfg.ucie.speed_grade=UcieSpeedGrade::Grade2;cfg.read_dispatch.wait=Tick{0};cfg.buffers.egress={slots,64*slots};cfg.ucie.overhead.response_fixed_latency=Tick{10000000};
 DeviceDriver d(desc,cfg,e);RoundRobinInterleaver map(GlobalByteAddress{0},1,g.channel_bytes(),4096);HostConfiguration hc;hc.writes=WriteCommandMode::Burst4096;HostDriver h(d,e,map,hc);bool measuring=false;std::uint64_t start=0; h.set_completion_handler([&](const GlobalCompletion&c){if(!measuring)return;if(c.result.id.value>=200){if(c.result.state!=LogicalResult::Success)throw std::logic_error("recovered read failed");++recovered;}std::cout<<"{\"kind\":\"complete\",\"id\":"<<c.result.id.value<<",\"success\":"<<(c.result.state==LogicalResult::Success)<<",\"ps\":"<<c.at.value-start<<"}\n";});h.start_incremental();h.submit({GlobalRequest{GlobalRequestId{1},Op::Write,GlobalByteAddress{0},12288,7}});e.run();
 for(unsigned p=0;p<2;++p){GlobalRequest r{GlobalRequestId{10+p},Op::Read,GlobalByteAddress{p*4096},p==0?128u:64u,0};r.expected_content=7;r.not_before=e.now();h.submit(r);e.run();}
 if(!h.workload_success())throw std::logic_error("warmup failed");
 start=e.now().value;measuring=true;std::cout<<"{\"kind\":\"case\",\"v3\":"<<v3<<",\"slots\":"<<slots<<",\"sensing\":"<<sensing<<",\"power\":"<<power<<"}\n";
 d.set_trace([&](const DeviceTrace&t){std::cout<<"{\"kind\":\"event\",\"action\":\""<<t.action<<"\",\"id\":"<<t.identity<<",\"page\":"<<(t.target?static_cast<long long>(t.target->page):-1)<<",\"ps\":"<<t.at.value-start<<",\"protected\":"<<d.cache().protected_slots()<<",\"filling\":"<<d.cache().filling_slots()<<",\"egress\":"<<d.egress(0).entries()<<",\"egress_bytes\":"<<d.egress(0).bytes()<<"}\n";
 if(!fired && ((sensing&&std::string(t.action)=="sense-issue")||(!sensing&&std::string(t.action)=="accepted"&&d.cache().protected_slots()==2))){
  fired=true;std::cout<<"{\"kind\":\"reset\",\"ps\":"<<t.at.value-start<<",\"protected\":"<<d.cache().protected_slots()<<",\"egress\":"<<d.egress(0).entries()<<",\"filling\":"<<d.cache().filling_slots()<<"}\n";
  if(power)d.reset_fault(0,true);else d.reset_csr_write(0,0x14,0x48424602);
  if(d.reset_recover(0))throw std::logic_error("premature recovery");
 }
 });


 for(unsigned p:{0u,1u,2u}){GlobalRequest r{GlobalRequestId{100+p},Op::Read,GlobalByteAddress{p*4096},p==0?128u:64u,0};r.expected_content=7;r.not_before=e.now();h.submit(r);}e.run();
 if(!fired||!h.activity().drained()||!d.activity().drained())throw std::logic_error("incomplete");std::cout<<"{\"kind\":\"done\",\"protected\":"<<d.cache().protected_slots()<<",\"filling\":"<<d.cache().filling_slots()<<",\"egress\":"<<d.egress(0).entries()<<",\"egress_bytes\":"<<d.egress(0).bytes()<<"}\n";
 e.advance_idle_to(Tick{e.now().value+1001});if(!d.reset_recover(0))throw std::logic_error("recovery blocked");d.reset_csr_write(0,0x0c,1);h.acknowledge_reset_loss();
 for(unsigned p=0;p<3;++p){GlobalRequest r{GlobalRequestId{200+p},Op::Read,GlobalByteAddress{p*4096},64,0};r.expected_content=7;r.not_before=e.now();h.submit(r);}e.run();
 if(recovered!=3||!h.activity().drained()||!d.activity().drained())throw std::logic_error("post-reset read failed");
 std::cout<<"{\"kind\":\"media\",\"tokens\":[";for(unsigned p=0;p<3;++p){auto a=d.physical_address({0,LocalByteAddress{p*4096}});auto data=d.media().read(a);if(!data)throw std::logic_error("missing recovered media");std::cout<<(p?",":"")<<data->at(0).value;}std::cout<<"]}\n";
 std::cout<<"{\"kind\":\"recovered\",\"protected\":"<<d.cache().protected_slots()<<",\"egress\":"<<d.egress(0).entries()<<",\"filling\":"<<d.cache().filling_slots()<<"}\n";

 }}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
