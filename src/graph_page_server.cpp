// Interactive normal-read dependency gate. Payload bytes live in the client
// sidecar; EventLab verifies symbolic content, not actual vector bytes.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include "online_hbm.hpp"
#include "strict_decimal.hpp"
#include <iostream>
#include <sstream>
#include <map>
#include <set>
#include <chrono>
#include <cstdlib>
#include <fstream>
#ifdef ANNS_GPROF
extern "C" void moncontrol(int);
#endif
using namespace hbf_eventlab;
using U=std::uint64_t;
void need(bool b){if(!b)throw std::runtime_error("graph page gate failed");}
int main(int argc,char**argv){try{
#ifdef ANNS_GPROF
 moncontrol(0);
#endif
 const bool unified=argc==4&&std::string(argv[3])=="--cuda-envelope-v1";
 const bool sparse=argc==5&&std::string(argv[3])=="--init-pages";
 need(argc==3||unified||sparse);
 U np=strict_decimal(argv[1],sparse?524288:262144),frames=strict_decimal(argv[2],8);
 need(np&&frames);
 std::set<U> initial_pages;
 if(sparse){
  std::ifstream input(argv[4]);need(bool(input));
  std::string token;
  while(input>>token)need(initial_pages.insert(strict_decimal(token,np-1)).second);
  need(input.eof()&&!input.bad()&&!initial_pages.empty());
 }
 Geometry g{2,1,16,256,np>262144?64u:32u,0};StaticDeviceDescription desc(g,{4096,8,false,true},{4096,Tick{100000000},g.block_group_dlus()});
 need(np*4096<=g.channel_bytes()*g.host_channels);
 EventQueue e;ExecutionConfiguration cfg;cfg.core_bytes_per_ns=16;cfg.read_dispatch.wait=Tick{0};cfg.ucie.accounting=LinkAccounting::PayloadV3;cfg.media_timing.sense=Tick{2720000};
 DeviceDriver d(desc,cfg,e);RoundRobinInterleaver map(GlobalByteAddress{0},2,g.channel_bytes(),4096);
 HostConfiguration hc;
 // Reserve a separate fragment allowance for programming the larger sparse backing.
 hc.max_logical_fragments=32'000'000+(sparse?np*4096/host_unit_bytes:0);
 hc.writes=WriteCommandMode::Burst4096;hc.hints=ReadHintMode::AllRegular;HostDriver h(d,e,map,hc);
 U digest=14695981039346656037ull;
 auto mix=[&](U v){for(int i=0;i<8;++i){digest^=(v>>(i*8))&255;digest*=1099511628211ull;}};
 bool trace_on=std::getenv("PAGE_TRACE")!=nullptr;
 std::ofstream trace;if(trace_on)trace.open(std::getenv("PAGE_TRACE"));
 hbfsim::physical::hbm::HbmConfig mem;mem.capacity_bytes=1<<20;mem.refresh_enabled=false;
 OnlineHbm hbm(mem,2048,[&](U t,std::function<void()> f){e.schedule_at(Tick{t},EventPhase::Completion,std::move(f));},[&](U k,U a,U b,U bytes){if(trace_on){mix(k);mix(a);mix(b);mix(bytes);}});
 U id=1,done=0,origin=0;std::map<U,U> pending;bool init=true;U loaded=0;
 h.set_completion_handler([&](const GlobalCompletion& c){need(c.result.state==LogicalResult::Success);if(init)return;U frame=pending.at(c.result.id.value);pending.erase(c.result.id.value);
  need(hbm.submit(e.now().value,true,frame*4096,4096,[&,frame](U,U){if(unified){++done;return;}need(hbm.submit(e.now().value,false,frame*4096,4096,[&](U,U){++done;}));}));});
 RuntimeProfile profile;if(std::getenv("PAGE_PROFILE")){h.set_runtime_profile(profile);d.set_runtime_profile(profile);}
 auto initialize_page=[&](U p){
  GlobalRequest w{GlobalRequestId{id++},Op::Write,GlobalByteAddress{p*4096},4096,1};
  w.not_before=Tick{e.now().value+1};h.submit(w);e.run();need(h.workload_success());
 };
 h.start_incremental();
 if(sparse){
  // NAND writes must program the prefix of each affected block in order.
  const U stride=g.host_channels*g.lanes();
  std::map<U,U> block_ends;
  for(U p:initial_pages){
   const auto logical=d.layout().logical_view(map.map(GlobalByteAddress{p*4096}));
   const U first=p-stride*logical.page;
   block_ends[first]=std::max(block_ends[first],p);
  }
  for(const auto& [first,last]:block_ends)
   for(U p=first;p<=last;p+=stride)initialize_page(p);
 }
 else{for(U p=0;p<np;++p)initialize_page(p);}
 if(const char* path=std::getenv("PAGE_PROFILE")){std::ofstream f(std::string(path)+".init");profile.write_json(f);}
 if(trace_on)d.set_trace([&](const DeviceTrace& t){for(const char* c=t.action;*c;++c){digest^=static_cast<unsigned char>(*c);digest*=1099511628211ull;}mix(t.at.value);mix(t.channel);mix(t.identity);mix(t.target.has_value());if(t.target){mix(t.target->channel);mix(t.target->die);mix(t.target->bank);mix(t.target->block);mix(t.target->page);mix(t.target->byte_offset);}});
 #ifdef ANNS_GPROF
 moncontrol(1);
#endif
 init=false;origin=e.now().value;std::cout<<"READY "<<np<<' '<<frames<<std::endl;
 // Versioned causal envelope: memory reads and measured CUDA service start
 // together after all page writes; consumer completes at max(read, CUDA).
 // This avoids summing a CUDA memory-access envelope with the same HBM reads.
 // It remains an explicit modeling approximation, not HBM calibration.
 std::string line;while(std::getline(std::cin,line)){
  if(line=="QUIT"){need(!loaded);break;}
  auto old_hbm=hbm.issue_wall_seconds();auto t0=std::chrono::steady_clock::now();
  std::istringstream in(line);std::string token;
  if(unified){
   need(bool(in>>token));
   if(token=="CONSUME"){
    need(loaded>0);need(bool(in>>token));U gpu_ps=strict_decimal(token,1000000000000ull);need(!(in>>token));
    U start=checked_add(e.now().value,1),memory_end=start,gpu_end=checked_add(start,gpu_ps);bool gpu_done=false;done=0;
    e.schedule_at(Tick{start},EventPhase::Completion,[&]{
     for(U frame=0;frame<loaded;++frame)need(hbm.submit(e.now().value,false,frame*4096,4096,[&](U,U end){memory_end=std::max(memory_end,end);++done;}));
    });
    e.schedule_at(Tick{gpu_end},EventPhase::Completion,[&]{gpu_done=true;});e.run();
    need(done==loaded&&gpu_done&&hbm.resident_bursts()==0&&e.now().value==std::max(memory_end,gpu_end));
    std::cout<<"CONSUMED "<<start-origin<<' '<<memory_end-origin<<' '<<gpu_end-origin<<' '<<e.now().value-origin<<std::endl;
    if(trace_on)trace<<"CONSUME "<<e.now().value-origin<<" "<<digest<<" "<<done<<"\n";
    loaded=0;continue;
   }
   need(token=="FETCH"&&!loaded);
  }
  std::vector<U> pages;while(in>>token)pages.push_back(strict_decimal(token,np-1));need(!pages.empty()&&pages.size()<=frames);done=0;
  if(sparse)for(U p:pages)need(initial_pages.contains(p));
  for(U f=0;f<pages.size();++f){GlobalRequest r{GlobalRequestId{id++},Op::Read,GlobalByteAddress{pages[f]*4096},4096};r.not_before=Tick{e.now().value+1};r.expected_content=1;pending[r.id.value]=f;h.submit(r);}
  auto t1=std::chrono::steady_clock::now();e.run();auto t2=std::chrono::steady_clock::now();
  need(done==pages.size()&&pending.empty()&&hbm.resident_bursts()==0&&h.activity().drained()&&d.activity().drained());
  if(trace_on)trace<<e.now().value-origin<<" "<<digest<<" "<<done<<"\n";
  auto t3=std::chrono::steady_clock::now();if(std::getenv("PAGE_PROFILE"))std::cerr<<"PROFILE "<<std::chrono::duration<double>(t1-t0).count()<<' '<<std::chrono::duration<double>(t2-t1).count()<<' '<<std::chrono::duration<double>(t3-t2).count()<<' '<<hbm.issue_wall_seconds()-old_hbm<<std::endl;
  if(unified)loaded=pages.size();
  std::cout<<(unified?"FETCHED ":"DONE ")<<e.now().value-origin<<' '<<done<<std::endl;
 }
 need(!loaded);
#ifdef ANNS_GPROF
 moncontrol(0);
#endif
if(const char* path=std::getenv("PAGE_PROFILE")){std::ofstream f(path);profile.write_json(f);}
}catch(const std::exception&x){std::cerr<<x.what()<<'\n';return 1;}}
