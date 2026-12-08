// Dynamic full-search co-simulation: no future trace and no fitted GPU costs.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include "online_hbm.hpp"
#include "backend.h"
#include <fstream>
#include <iostream>
#include <vector>
#include <map>
#include <set>
#include <deque>
#include <cmath>
#include <iomanip>
#include <chrono>
using namespace hbf_eventlab;using U=uint64_t;using I=uint32_t;
void need(bool v,const char*s){if(!v)throw std::runtime_error(s);}
U ticks(double us){need(std::isfinite(us)&&us>=0,"invalid GPU timing");return std::max(U(1),U(std::ceil(us*1000000.)));}
struct Task{I page;U id,issue,ready,frame;};
void run(int qi,int extra,int frames,int batch,bool overlap,U sense,int channels,int core,int rep,std::ofstream&out,bool ledger){
 auto startwall=std::chrono::steady_clock::now();
 Geometry geo{I(channels),1,16,256,512,0};StaticDeviceDescription desc(geo,{4096,8,false,true},{4096,Tick{100000000},geo.block_group_dlus()});
 EventQueue e;ExecutionConfiguration ec;ec.core_bytes_per_ns=core;ec.read_dispatch.wait=Tick{0};ec.ucie.accounting=LinkAccounting::PayloadV3;ec.ucie.speed_grade=UcieSpeedGrade::Grade3;ec.media_timing.sense=Tick{sense};DeviceDriver d(desc,ec,e);RoundRobinInterleaver mapping(GlobalByteAddress{0},channels,geo.channel_bytes(),4096);
 HostConfiguration hc;hc.max_open_dlus_per_channel=64;hc.max_logical_fragments=0;hc.max_resident_fragments=65536;hc.writes=WriteCommandMode::Burst4096;hc.hints=ReadHintMode::AllRegular;HostDriver h(d,e,mapping,hc);
 hbfsim::physical::hbm::HbmConfig mem;mem.capacity_bytes=8ull<<30;mem.refresh_enabled=false;U hbmbytes=0;
 OnlineHbm hbm(mem,U(frames)*128,[&](U t,std::function<void()>f){e.schedule_at(Tick{t},EventPhase::Completion,std::move(f));},[&](U,U,U,U b){hbmbytes+=b;});
 std::ofstream log;if(ledger)log.open("ledger-q"+std::to_string(qi)+"-k"+std::to_string(extra)+"-r"+std::to_string(rep)+".jsonl");
 auto record=[&](const char*type,U page,U id,U value=0){if(ledger)log<<"{\"event\":\""<<type<<"\",\"t_ps\":"<<e.now().value<<",\"page\":"<<page<<",\"id\":"<<id<<",\"value\":"<<value<<"}\n";};
 std::deque<I>todo;std::deque<Task>ready;std::map<U,Task>pending;std::set<I>imported,scored;std::set<U>freeframes;for(int i=0;i<frames;i++)freeframes.insert(i);
 U reads=0,demanded=0,rounds=0,remaining=0,credit=0,peakcredit=0,peakframes=0,serial=1,steps=0,scorework=0,mergework=0,ctrlwork=0,overlaptime=0,readtime=0,gputime=0,last=0,finish=0;bool busy=false,finished=false,scheduled=false;int gpu_pages_final=0,hits=0;I answers[10];
 auto account=[&]{U dt=e.now().value-last;if(credit)readtime+=dt;if(busy)gputime+=dt;if(credit&&busy)overlaptime+=dt;last=e.now().value;};
 std::function<void()>pump,schedule,control;std::function<void(WaveInfo)>accept;
 schedule=[&]{if(!scheduled){scheduled=true;e.schedule_at(Tick{e.now().value+1},EventPhase::Completion,[&]{scheduled=false;pump();});}};
 accept=[&](WaveInfo w){need(!remaining&&todo.empty()&&pending.empty()&&ready.empty(),"next wave before all scoring");if(w.done){gpu_answer(answers,&hits,&gpu_pages_final);need(U(gpu_pages_final)==reads,"GPU/read count mismatch");finished=true;finish=e.now().value;record("query_done",0,0,reads);return;}
 if(!w.n){control();return;}std::vector<I>pages(w.n);gpu_pages(pages.data());need(w.nd>=0&&w.nd<=w.n,"bad demand count");std::sort(pages.begin(),pages.begin()+w.nd);std::sort(pages.begin()+w.nd,pages.end());std::set<I>unique(pages.begin(),pages.end());need(unique.size()==pages.size(),"duplicate wave page");++rounds;demanded+=w.nd;remaining=pages.size();record("wave_known",rounds,0,w.n);
 for(I p:pages){need(p<3333334&&!imported.count(p)&&!scored.count(p),"reissued page");PageData data;for(U j=0;j<64;j++)data[j]=token_for(1,GlobalByteAddress{U(p)*4096+j*64});d.import_initial_page(mapping.map(GlobalByteAddress{U(p)*4096}),data);imported.insert(p);todo.push_back(p);}schedule();};
 control=[&]{need(!busy,"control overlap");auto w=gpu_next();U duration=ticks(w.control_us);ctrlwork+=duration;account();busy=true;record("control_start",rounds,0,duration);e.schedule_at(Tick{e.now().value+duration},EventPhase::Completion,[&,w]{account();busy=false;record("control_done",rounds,0);accept(w);});};
 h.set_completion_handler([&](const GlobalCompletion&r){need(r.result.state==LogicalResult::Success,"HBF token/read failure");U id=r.result.id.value;need(pending.count(id),"unknown HBF completion");Task t=pending.at(id);pending.erase(id);account();--credit;record("read_done",t.page,t.id);
 // Separate transfer staging frames from persistent scored-page cache.
 need(hbm.submit(e.now().value,true,(1ull<<30)+t.frame*4096,4096,[&,t](U,U){Task x=t;x.ready=e.now().value;ready.push_back(x);record("frame_ready",x.page,x.id);schedule();}),"HBM credits exhausted");schedule();});
 pump=[&]{if(finished)return;
 if(overlap||!busy){while(!todo.empty()&&!freeframes.empty()&&credit<U(frames)){I p=todo.front();Task t{p,serial,e.now().value,0,*freeframes.begin()};GlobalRequest r{GlobalRequestId{serial},Op::Read,GlobalByteAddress{U(p)*4096},4096};r.expected_content=1;r.not_before=Tick{e.now().value+1};r.offered_at=e.now();auto a=h.try_submit(r);if(a.disposition!=InputDisposition::Registered)break;todo.pop_front();freeframes.erase(t.frame);pending[serial++]=t;account();++credit;++reads;peakcredit=std::max(peakcredit,credit);peakframes=std::max(peakframes,U(frames-freeframes.size()));record("read_issue",p,t.id);}}
 if(busy||(!overlap&&(credit||hbm.resident_bursts())))return;
 // Coalesce available pages, but never wait for unavailable frames (bounded pool).
 bool tail=todo.empty()&&pending.empty()&&!hbm.resident_bursts();
 if(!ready.empty()&&(ready.size()>=U(batch)||tail)){
  std::vector<Task>tasks;std::vector<I>pages;while(!ready.empty()&&pages.size()<U(batch)){Task t=ready.front();ready.pop_front();need(t.ready<=e.now().value&&!scored.count(t.page),"score visibility/duplicate");tasks.push_back(t);pages.push_back(t.page);}
  Timing timing=gpu_take(pages.data(),pages.size());U duration=ticks(timing.span_us);scorework+=ticks(timing.score_us);mergework+=ticks(timing.merge_us);account();busy=true;for(auto&t:tasks)record("score_start",t.page,t.id,duration);
  e.schedule_at(Tick{e.now().value+duration},EventPhase::Completion,[&,tasks]{account();busy=false;for(auto&t:tasks){need(scored.insert(t.page).second&&freeframes.insert(t.frame).second&&remaining>0,"score/frame accounting");--remaining;record("score_done",t.page,t.id);}if(!remaining){need(todo.empty()&&pending.empty()&&ready.empty()&&!hbm.resident_bursts(),"early wave finish");control();}else schedule();});
 }
 };
 h.start_incremental();auto first=gpu_begin(qi,extra);ctrlwork+=ticks(first.control_us);busy=true;e.schedule_at(Tick{ticks(first.control_us)},EventPhase::Completion,[&,first]{account();busy=false;accept(first);});
 while(e.run_next()){if(++steps%10000000==0)std::cerr<<"progress q="<<qi<<" k="<<extra<<" events="<<steps<<" reads="<<reads<<"\n";}account();need(finished&&!busy&&!credit&&freeframes.size()==U(frames)&&pending.empty()&&ready.empty()&&todo.empty()&&hbm.resident_bursts()==0,"unfinished full search");need(h.workload_success()&&h.activity().drained()&&d.activity().drained(),"EventLab drainage failure");need(hbmbytes==reads*4096,"HBM bytes mismatch");
 out<<std::setprecision(15)<<"{\"query\":"<<qi<<",\"k\":"<<extra<<",\"rep\":"<<rep<<",\"frames\":"<<frames<<",\"batch_pages\":"<<batch<<",\"overlap\":"<<overlap<<",\"sense_ps\":"<<sense<<",\"channels\":"<<channels<<",\"core_GBs_per_channel\":"<<core<<",\"latency_ps\":"<<finish<<",\"pages\":"<<reads<<",\"demand_pages\":"<<demanded<<",\"rounds\":"<<rounds<<",\"score_ps\":"<<scorework<<",\"merge_ps\":"<<mergework<<",\"control_ps\":"<<ctrlwork<<",\"HBF_outstanding_ps\":"<<readtime<<",\"GPU_busy_ps\":"<<gputime<<",\"overlap_ps\":"<<overlaptime<<",\"peak_inflight_pages\":"<<peakcredit<<",\"peak_frames\":"<<peakframes<<",\"events\":"<<steps<<",\"recall\":"<<hits/10.<<",\"ids\":[";for(int j=0;j<10;j++)out<<(j?",":"")<<answers[j];out<<"],\"simulator_wall_s\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-startwall).count()<<"}\n";out.flush();std::cerr<<"DONE q="<<qi<<" k="<<extra<<" latency_ms="<<finish/1.e9<<" pages="<<reads<<"\n";
}
int main(int argc,char**argv){try{need(argc==11,"cosim q0 q1 k0 k1 frames batch overlap sense_us channels output");int q0=atoi(argv[1]),q1=atoi(argv[2]),k0=atoi(argv[3]),k1=atoi(argv[4]),frames=atoi(argv[5]),batch=atoi(argv[6]),ov=atoi(argv[7]),channels=atoi(argv[9]);need(frames>=batch&&batch>0&&frames<=4096,"batch/frame configuration");gpu_create(); // Warm CUDA families on a different query, outside simulated clocks.
 for(int k=k0;k<=k1;k++){auto w=gpu_begin(48,k);while(!w.done){if(w.n)gpu_take(nullptr,w.n);w=gpu_next();}}
 std::ofstream out(argv[10]);for(int qi=q0;qi<q1;qi++){if(qi>=88&&qi<112)continue;for(int k=k0;k<=k1;k++)run(qi,k,frames,batch,ov,U(atof(argv[8])*1000000),channels,188,0,out,qi==q0&&k==k0);}
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<"\n";return 2;}}
