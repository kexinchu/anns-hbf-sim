// Functional online media feedback fixture. All compute/link costs are assumptions.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <deque>
#include <map>
#include <memory>
#include <cstdlib>
#include <cstdio>
#include "haven_input.hpp"
#include "haven_compute.hpp"
#include "strict_decimal.hpp"
using namespace hbf_eventlab;
using U=std::uint64_t;
int main(int argc,char**argv){try{
 std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10);
 if(argc!=4&&argc!=5&&argc!=7&&argc!=8)throw std::invalid_argument("slots page_qd compute_ps|mac32-v1|mac32-stream-v1|mac32-stream-frames2-v1 [layout [data.bin query.bin [--per-job-queries]]]");
 if(argc==8&&std::string(argv[7])!="--per-job-queries")throw std::invalid_argument("unknown query mode");
 const char* diagnostic_env=std::getenv("HAVEN_DIAGNOSTICS");
 if(diagnostic_env&&std::string(diagnostic_env)!="1")throw std::invalid_argument("HAVEN_DIAGNOSTICS must be 1 when set");
 const bool diagnostic=diagnostic_env!=nullptr;
 const char* cache_prep=std::getenv("HAVEN_CACHE_PREP");
 if(cache_prep&&std::string(cache_prep)!="read-pages-v1")throw std::invalid_argument("unknown cache preparation");
 U preread_pages=0;
 const char* stage_model=std::getenv("HAVEN_STAGE_LINK_MODEL");
 const char* stage_rate=std::getenv("HAVEN_STAGE_LINK_GBPS");
 if(bool(stage_model)!=bool(stage_rate)||
    (stage_model&&std::string(stage_model)!="packed-v1"))
  throw std::invalid_argument("stage link requires packed-v1 and explicit GBPS");
 const U stage_gbps=stage_rate?strict_decimal(stage_rate,1000000):0;
 if(stage_rate&&!stage_gbps)throw std::invalid_argument("stage link bandwidth must be positive");
 const bool bounded=std::string(argv[3])=="mac32-stream-frames2-v1";
 const char* page_policy=std::getenv("HAVEN_PAGE_POLICY");
 if(page_policy&&(!bounded||std::string(page_policy)!="eligible-fifo-v1"))
  throw std::invalid_argument("page policy requires eligible-fifo-v1 and bounded frames");
 const bool streaming=bounded||std::string(argv[3])=="mac32-stream-v1";
 const bool mac32=streaming||std::string(argv[3])=="mac32-v1";
 if(mac32&&argc<5)throw std::invalid_argument("mac32-v1 requires vector payload layout");
 U slots=strict_decimal(argv[1],32),qd=strict_decimal(argv[2],64),compute=mac32?1:strict_decimal(argv[3],1000000000);
 if(!slots||slots>32||!qd||qd>64||!compute||compute>1000000000)throw std::invalid_argument("invalid resources");
 std::vector<std::vector<unsigned>> jobs;std::string line;unsigned maxpage=0;
 while(std::getline(std::cin,line)) {
  if(jobs.size()==32)throw std::invalid_argument("too many jobs");
  std::istringstream in(line);std::vector<unsigned> p;std::string token;
  while(in>>token) {
   if(p.size()==1024)throw std::invalid_argument("too many candidates");
   const auto x=static_cast<unsigned>(strict_decimal(token,1023));
   p.push_back(x);maxpage=std::max(maxpage,x);
  }
  if(!in.eof()||p.empty())throw std::invalid_argument("invalid pages");
  jobs.push_back(std::move(p));
 }
 if(std::cin.bad()||std::ferror(stdin)||!std::cin.eof())throw std::invalid_argument("input stream failure");
 if(jobs.empty()||jobs.size()>32)throw std::invalid_argument("invalid jobs");
 std::unique_ptr<HavenPayload> payload;
 if(argc>=5){std::string layout=argv[4];unsigned dim=layout=="u8-128"?128:layout=="u8-100"?100:layout=="f32-768"?768:0;if(!dim)throw std::invalid_argument("unknown layout");unsigned element=dim==768?4:1;if(argc>=7){auto [query,data]=haven_load(dim,element,argv[5],argv[6],argc==8?jobs.size():1);payload=std::make_unique<HavenPayload>(dim,element,jobs,std::move(query),std::move(data));}else payload=std::make_unique<HavenPayload>(dim,element,jobs);jobs=payload->pages();maxpage=0;for(auto&row:jobs)for(auto p:row)maxpage=std::max(maxpage,p);}
 if(stage_model&&!payload)throw std::invalid_argument("packed-v1 requires vector payload");
 // Explicit logical encoding: f64 query coordinates, u32 candidate IDs,
 // f64 score + u32 ID results, no padding/headers. Not the paper's wire format.
 auto stage_bytes=[&](unsigned j,bool response)->U{
  return response?U(payload->scores.at(j).size())*12:
   U(payload->dim)*8+U(payload->ids.at(j).size())*4;
 };
 auto stage_duration=[&](unsigned j,bool response)->U{
  return stage_model?(stage_bytes(j,response)*1000+stage_gbps-1)/stage_gbps:1000;
 };
 const char* fault=std::getenv("HAVEN_PAYLOAD_FAULT");
 Geometry g{1,1,2,256,8,0};StaticDeviceDescription desc(g,{4096,8,false,true},{4096,Tick{100000000},g.block_group_dlus()});
 EventQueue e;ExecutionConfiguration cfg;cfg.media_timing.sense=Tick{2720000};cfg.read_dispatch.wait=Tick{0};cfg.ucie.accounting=LinkAccounting::PayloadV3;
 DeviceDriver d(desc,cfg,e);RoundRobinInterleaver map(GlobalByteAddress{0},1,g.channel_bytes(),4096);HostConfiguration hc;hc.writes=WriteCommandMode::Burst4096;HostDriver h(d,e,map,hc);
 std::map<std::string,U> diagnostic_actions;
 U diagnostic_start_events=0;
 if(diagnostic)d.set_trace([&](const DeviceTrace& trace){++diagnostic_actions[trace.action];});
 constexpr U sort_pass_ps=36000;
 bool measuring=false;U origin=0,id=10000,linkfree=0,macfree=0,sortfree=0;unsigned active=0,nextjob=0,done=0,inflight=0;
 std::vector<unsigned> remaining;for(auto&p:jobs)remaining.push_back(p.size());
 std::deque<std::pair<unsigned,unsigned>> waiting;std::map<U,std::pair<unsigned,unsigned>> pending;
 auto log=[&](const char* event,unsigned job){std::cout<<"{\"event\":\""<<event<<"\",\"job\":"<<job<<",\"t\":"<<e.now().value-origin<<"}\n";};
 std::function<void()> admit,pump;
 auto reserve=[&](unsigned job,const char* stage,U&free,U duration,std::function<void()> callback){U start=std::max(free,e.now().value),end=start+duration;free=end;std::cout<<"{\"event\":\"reserve\",\"job\":"<<job<<",\"stage\":\""<<stage<<"\",\"t\":"<<e.now().value-origin<<",\"start\":"<<start-origin<<",\"end\":"<<end-origin<<"}\n";e.schedule_at(Tick{end},EventPhase::Completion,[&,job,stage,callback]{log(stage,job);callback();});};
 std::vector<std::set<unsigned>> scheduled(jobs.size());
 std::vector<unsigned> frames(jobs.size(),0);
 auto finish_compute=[&](unsigned j){reserve(j,"sort",sortfree,sort_pass_ps*(payload?payload->passes(j):1),[&,j]{if(payload)payload->select(j);reserve(j,"egress",linkfree,stage_duration(j,true),[&,j]{if(payload){std::cout<<"{\"event\":\"result\",\"job\":"<<j<<",\"t\":"<<e.now().value-origin<<",\"topk\":[";bool first=true;for(auto [score,key]:payload->scores[j]){if(!first)std::cout<<",";first=false;std::cout<<"["<<score<<","<<key<<"]";}std::cout<<"]}\n";payload->release(j);}--active;++done;log("release",j);admit();});});};
 auto stream_ready=[&](unsigned j){
  for(unsigned candidate:payload->ids.at(j)){
   if(scheduled[j].count(candidate)||!payload->candidate_ready(j,candidate))continue;
   scheduled[j].insert(candidate);
   U start=std::max(macfree,e.now().value),end=start+haven_mac32_v1(1,payload->dim);macfree=end;
   std::cout<<"{\"event\":\"vector_reserve\",\"job\":"<<j<<",\"candidate\":"<<candidate<<",\"t\":"<<e.now().value-origin<<",\"start\":"<<start-origin<<",\"end\":"<<end-origin<<"}\n";
   e.schedule_at(Tick{end},EventPhase::Completion,[&,j,candidate]{
    payload->compute_candidate(j,candidate);
    std::cout<<"{\"event\":\"vector_compute\",\"job\":"<<j<<",\"candidate\":"<<candidate<<",\"t\":"<<e.now().value-origin<<"}\n";
    if(bounded){
     for(unsigned page:payload->retire_consumed_pages(j)){
      if(!frames[j])throw std::logic_error("frame underflow");--frames[j];
      std::cout<<"{\"event\":\"frame_release\",\"job\":"<<j<<",\"page\":"<<page<<",\"t\":"<<e.now().value-origin<<"}\n";
     }
     pump();
    }
    if(payload->stage.at(j)==HavenPayload::Stage::Computed){log("compute",j);finish_compute(j);}
   });
  }
 };
 pump=[&]{while(inflight<qd&&!waiting.empty()){
   auto next=waiting.begin();
   if(page_policy){
    // Explicit alternative policy: preserve each job's page order and frame budget.
    while(next!=waiting.end()&&frames[next->first]==2)++next;
    if(next==waiting.end())break;
   }
   auto [j,p]=*next;if(bounded&&frames[j]==2)break;
   waiting.erase(next);if(bounded)++frames[j];U key=id++;pending[key]={j,p};++inflight;std::cout<<"{\"event\":\"submit\",\"job\":"<<j<<",\"id\":"<<key<<",\"page\":"<<p<<",\"t\":"<<e.now().value-origin<<"}\n";GlobalRequest r{GlobalRequestId{key},Op::Read,GlobalByteAddress{U(p)*4096},4096,0};r.expected_content=7;r.not_before=e.now();h.submit(r);}};
 admit=[&]{while(active<slots&&nextjob<jobs.size()){unsigned j=nextjob++;++active;log("admit",j);reserve(j,"ingress",linkfree,stage_duration(j,false),[&,j]{for(auto p:jobs[j])waiting.push_back({j,p});pump();});}};
 h.set_completion_handler([&](const GlobalCompletion&c){if(!measuring)return;if(c.result.state!=LogicalResult::Success)throw std::runtime_error("media failure");auto it=pending.find(c.result.id.value);if(it==pending.end())throw std::runtime_error("unknown completion");auto [j,p]=it->second;pending.erase(it);--inflight;std::cout<<"{\"event\":\"page_done\",\"job\":"<<j<<",\"id\":"<<c.result.id.value<<",\"page\":"<<p<<",\"t\":"<<e.now().value-origin<<"}\n";
 if(payload&&(!fault||std::string(fault)!="drop"))payload->deliver(j,p,fault&&std::string(fault)=="wrong_page");
 if(--remaining[j]==0){log("media_done",j);if(!streaming)reserve(j,"compute",macfree,mac32?haven_mac32_v1(payload->ids.at(j).size(),payload->dim):compute,[&,j]{if(payload)payload->compute(j);finish_compute(j);});}
 if(streaming)stream_ready(j);
 pump();});
 h.start_incremental();h.submit({GlobalRequest{GlobalRequestId{1},Op::Write,GlobalByteAddress{0},(maxpage+1)*4096,7}});e.run();if(!h.workload_success())throw std::runtime_error("initialization failed");if(cache_prep){
  // Preparation is explicit serial ascending-page reads, not a guarantee of residency.
  std::set<unsigned> pages;for(const auto& job:jobs)pages.insert(job.begin(),job.end());
  for(unsigned page:pages){GlobalRequest r{GlobalRequestId{2+preread_pages},Op::Read,GlobalByteAddress{U(page)*4096},4096,0};r.expected_content=7;r.not_before=e.now();h.submit(r);e.run();++preread_pages;}
  if(!h.workload_success()||!h.activity().drained()||!d.activity().drained())throw std::runtime_error("cache preparation failed");
 }
 origin=e.now().value;linkfree=macfree=sortfree=origin;diagnostic_actions.clear();diagnostic_start_events=e.executed();measuring=true;admit();e.run();
 if((bounded&&std::any_of(frames.begin(),frames.end(),[](unsigned n){return n!=0;}))||(payload&&!payload->drained())||done!=jobs.size()||active||inflight||!pending.empty()||!waiting.empty()||!h.activity().drained()||!d.activity().drained())throw std::runtime_error("resource leak");
 if(diagnostic){
  std::cerr<<"{\"kind\":\"haven_diagnostic_v1\",\"executed_events\":"<<e.executed()-diagnostic_start_events<<",\"elapsed_ps\":"<<e.now().value-origin<<",\"actions\":{";
  bool first=true;for(const auto& [action,count]:diagnostic_actions){if(!first)std::cerr<<",";first=false;std::cerr<<"\""<<action<<"\":"<<count;}
  std::cerr<<"},\"model\":{\"schema\":\"haven-functional-model-v1\",\"mode\":\""<<argv[3]
   <<"\",\"slots\":"<<slots<<",\"page_qd\":"<<qd<<",\"frame_limit_per_job\":"<<(bounded?"2":"null")
   <<",\"geometry\":["<<g.host_channels<<","<<g.dies_per_channel<<","<<g.banks_per_die<<","<<g.pages_per_block<<","<<g.blocks_per_bank<<","<<g.spare_blocks_per_bank<<"]"
   <<",\"sense_ps\":"<<cfg.media_timing.sense.value<<",\"cache_access_ps\":"<<cfg.media_timing.cache_access.value
   <<",\"core_bytes_per_ns\":"<<cfg.core_bytes_per_ns<<",\"core_propagation_ps\":"<<cfg.core_propagation.value
   <<",\"ucie_grade\":"<<static_cast<unsigned>(cfg.ucie.speed_grade)<<",\"ucie_effective_GBps\":"<<cfg.ucie.effective_gbytes_per_second()
   <<",\"accounting\":\""<<(cfg.ucie.accounting==LinkAccounting::PayloadV3?"payload-v3":"service-v2")<<"\""
   <<",\"request_control_bytes\":"<<cfg.ucie.overhead.request_control_bytes<<",\"response_control_bytes\":"<<cfg.ucie.overhead.response_control_bytes
   <<",\"request_fixed_ps\":"<<cfg.ucie.overhead.request_fixed_latency.value<<",\"response_fixed_ps\":"<<cfg.ucie.overhead.response_fixed_latency.value
   <<",\"ingress_capacity\":["<<cfg.buffers.ingress.entries<<","<<cfg.buffers.ingress.payload_bytes<<"],\"egress_capacity\":["<<cfg.buffers.egress.entries<<","<<cfg.buffers.egress.payload_bytes<<"]"
   <<",\"dimension\":"<<(payload?payload->dim:0)<<",\"element_bytes\":"<<(payload?payload->element:0)
   <<",\"stage_link_ps\":"<<(stage_model?"null":"1000")<<",\"sort_pass_ps\":"<<sort_pass_ps
   <<(page_policy?",\"page_policy\":\"eligible-fifo-v1\"":"")
   <<(stage_model?",\"stage_link_model\":\"packed-v1\",\"stage_link_duplex\":\"shared-half-duplex\",\"stage_link_GBps\":"+std::to_string(stage_gbps):"")
   <<(cache_prep?",\"cache_preparation\":\"read-pages-v1\",\"preread_pages\":"+std::to_string(preread_pages):"")
   <<",\"arrival\":\"all-ready-fifo\",\"timing_origin\":\""<<(cache_prep?"after-page-preread":"after-initialization")<<"\",\"cache_policy\":\""<<(cfg.cache_hit_recency?"lru":"fifo")<<"\""
   <<",\"paper_topology_matched\":false,\"hardware_calibrated\":false},\"performance_ready\":false}\n";
 }
 std::cout<<"{\"event\":\"summary\",\"completed\":"<<done<<",\"performance_ready\":false}\n";
}catch(const std::exception&ex){std::cerr<<ex.what()<<'\n';return 1;}}
