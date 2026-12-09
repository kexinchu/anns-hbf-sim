#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include <iostream>
using namespace hbf_eventlab;using U=uint64_t;
void check(bool b){if(!b)throw std::runtime_error("image probe mismatch");}
std::pair<U,U> test(bool image,U page){Geometry g{2,1,16,256,512,0};StaticDeviceDescription desc(g,{4096,8,false,true},{4096,Tick{100000000},g.block_group_dlus()});EventQueue e;ExecutionConfiguration c;c.core_bytes_per_ns=16;c.read_dispatch.wait=Tick{0};c.ucie.accounting=LinkAccounting::PayloadV3;c.media_timing.sense=Tick{2720000};DeviceDriver d(desc,c,e);RoundRobinInterleaver map(GlobalByteAddress{0},2,g.channel_bytes(),4096);HostConfiguration hc;hc.writes=WriteCommandMode::Burst4096;hc.hints=ReadHintMode::AllRegular;HostDriver h(d,e,map,hc);PageData data;for(U i=0;i<64;i++)data[i]=token_for(1,GlobalByteAddress{page*4096+i*64});
 if(image){d.import_initial_page(map.map(GlobalByteAddress{page*4096}),data);bool rejected=false;try{d.import_initial_page(map.map(GlobalByteAddress{page*4096}),data);}catch(const std::logic_error&){rejected=true;}check(rejected);}
 h.start_incremental();if(!image){h.submit(GlobalRequest{GlobalRequestId{1},Op::Write,GlobalByteAddress{page*4096},4096,1});e.run();check(h.workload_success());}
 U times[2];for(int k=0;k<2;k++){GlobalRequest r{GlobalRequestId{U(k+2)},Op::Read,GlobalByteAddress{page*4096},4096};r.expected_content=1;r.not_before=Tick{e.now().value+1};U start=e.now().value;h.submit(r);e.run();check(h.workload_success());times[k]=e.now().value-start;}
 bool late=false;try{d.import_initial_page(map.map(GlobalByteAddress{page*4096+4096}),data);}catch(const std::logic_error&){late=true;}check(late);check(h.activity().drained()&&d.activity().drained());return {times[0],times[1]};}
int main(){try{auto a=test(false,0),b=test(true,0),far=test(true,3333333);check(a==b);std::cout<<"{\"pass\":true,\"normal_vs_image_read_times_identical\":true,\"duplicate_and_late_import_rejected\":true,\"large_page\":3333333,\"first_ps\":"<<b.first<<",\"second_ps\":"<<b.second<<",\"far_first_ps\":"<<far.first<<"}\n";}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
