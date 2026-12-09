// Dynamic full-search co-simulation: no future trace and no fitted GPU costs.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include "online_hbm.hpp"
#include "backend.h"
#include "physical/hbf/hbf_device.hpp"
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
#include <numeric>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <cstdlib>
static std::string trace_prefix;
struct Request{int slot;I page;U id=0,frame=0;int state=0;bool required=false,origin_pref=false,urgent=false,expired=false,held=false;};
// state0 queued,1 HBF,2 HBM,3 ready,4 scoring,5 scored,6 committed,7 discarded/cancelled.
using R=std::shared_ptr<Request>;
struct Checkpoint{int wave;std::vector<I>need,pages;};
static std::map<int,std::vector<Checkpoint>> checkpoint_input;
void load_checkpoints(int B){std::ifstream f("checkpoints-b"+std::to_string(B)+".bin",std::ios::binary);auto get=[&](){I x;f.read((char*)&x,4);need(bool(f),"bad checkpoint input");return x;};I n=get();for(I z=0;z<n;z++){int qi=get();Checkpoint c;c.wave=get();int nn=get(),np=get();c.need.resize(nn);c.pages.resize(np);for(auto&x:c.need)x=get();for(auto&x:c.pages)x=get();checkpoint_input[qi].push_back(std::move(c));}}
struct Query{std::set<I> scored_trace,ideal_cache,attempted_trace;size_t checkpoint=0;U ideal_hits=0,checkpoints_fired=0;int qi,phase=0; //0 init,1 navigation,2 demand wave,3 merge,4 GPU active,5 terminal
 std::unordered_map<I,R>requests;std::deque<R>todoD,todoP,readyD,readyP;
 std::set<I>activePref;std::vector<R>waveScored,specScored;
 std::vector<U>hashes;U remaining=0,reads=0,demanded=0,rounds=0,finish=0,score=0,merge=0,control=0;
 U host_notify=0;U notifications=0,fair_grants=0;U signals=0,signal_cost=0,ready_hits=0,inflight_hits=0,rereads=0;U proposed=0,pref_reads=0,promoted=0,cancelled=0,discarded=0,rejected=0,spec_scored=0,spec_committed=0,mandatory_scored=0,read_after_return=0,opportunistic_jobs=0,piggyback_jobs=0,piggyback_pages=0;
 I ids[10];int hits=0;int peakPref=0;};
void run(const std::vector<int>&qids,int mode,int frames,int batch,int burst,std::ofstream&out,std::ofstream&summary,std::ofstream&audit,bool ledger){
 auto startwall=std::chrono::steady_clock::now();U sense=20000000;
 EventQueue e;
 hbfsim::physical::hbf::HbfConfig hc;
 // Existing HBXim server profile, explicit 3-stack / 20us sensitivity.
 hc.stacks=3;hc.channels_per_stack=8;hc.dies_per_channel=1;hc.planes_per_die=4;
 hc.blocks_per_plane=4096;hc.pages_per_block=256;hc.page_size_bytes=4096;hc.oob_bytes_per_page=224;
 hc.media_lanes_per_plane=16;hc.subarrays_per_plane=32;hc.page_buffer_banks_per_plane=16;
 hc.t_read_page_ns=double(sense)/1000.;hc.ecc_decode_raw_bandwidth_GBps_per_die=135;
 hc.ecc_encode_raw_bandwidth_GBps_per_die=135;hc.channel_bandwidth_GBps=135;
 hc.hb_io_bandwidth_GBps=1024;hc.tsv_bandwidth_GBps=1096;
 hc.page_read_queue_depth_per_stack=2048;hc.read_buffer_pages=0;hc.page_run_acceleration=false;
 hbfsim::physical::hbf::HbfDevice hbf(hc);
 hbf.prepopulate_read_only_logical_page_range(0,3333334);
 hbfsim::physical::hbm::HbmConfig mem;mem.capacity_bytes=8ull<<30;mem.stacks=4;mem.channels_per_stack=16;mem.pin_rate_Gbps=8;mem.refresh_enabled=false;U hbmbytes=0;
 // Use HBXim's public whole-request HBM issue API; its internal bank/PC
 // scheduler handles bursts. Do not force one active burst per PC in the adapter.
 hbfsim::physical::hbm::HbmDevice hbmdevice(mem);U hbmpending=0;
 auto write_cache=[&](U addr,std::function<void()>complete){
  hbfsim::physical::PhysicalRequest r;r.id="hbm-"+std::to_string(addr);r.tier=hbfsim::physical::Tier::HBM;r.op=hbfsim::physical::Op::Write;r.arrival_ns=double(e.now().value)/1000.;r.addr=addr;r.bytes=4096;r.trace.retain_completion_diagnostics=false;
  auto receipt=hbmdevice.issue(r);need(receipt.finish_ns>=r.arrival_ns&&receipt.logical_bytes==4096,"invalid HBM receipt");hbmbytes+=receipt.physical_bytes;++hbmpending;
  e.schedule_at(Tick{U(std::ceil(receipt.finish_ns*1000.))},EventPhase::Completion,[&,complete]{--hbmpending;complete();});
 };


 bool replay=mode>=13;bool fused=(mode==8||mode==10||mode==12),fair=(mode==9||mode==10||mode==12||mode==13);
 bool normal_first=getenv("PRESSURE_NORMAL_FIRST")&&std::string(getenv("PRESSURE_NORMAL_FIRST"))=="1";
 gpu_mode(mode);int policy=(mode==0||mode>=6)?0:(mode==4?10:(mode==5?11:8));
 std::vector<Query>qs(qids.size());for(int i=0;i<(int)qids.size();i++)qs[i].qi=qids[i];int B=qs.size();
 std::ofstream log;if(ledger)log.open(trace_prefix+"-ledger-b"+std::to_string(B)+"-q"+std::to_string(qids[0])+"-m"+std::to_string(mode)+".jsonl");
 auto record=[&](const char*event,int slot,U page,U id,U value=0){if(ledger)log<<"{\"event\":\""<<event<<"\",\"t_ps\":"<<e.now().value<<",\"slot\":"<<slot<<",\"page\":"<<page<<",\"id\":"<<id<<",\"value\":"<<value<<"}\n";};
 auto audit_pages=[&](const char*event,int slot,int round,int nd,const std::vector<I>&ps){if(audit){audit<<"{\"event\":\""<<event<<"\",\"t_ps\":"<<e.now().value<<",\"B\":"<<B<<",\"mode\":"<<mode<<",\"query\":"<<qs[slot].qi<<",\"round\":"<<round<<",\"nd\":"<<nd<<",\"pages\":[";for(int i=0;i<(int)ps.size();i++)audit<<(i?",":"")<<ps[i];audit<<"]}\n";audit.flush();}};
 std::set<U>freeframes;for(int i=0;i<frames;i++)freeframes.insert(i);
 U ideal_count=0;U credit=0,reads=0,serial=1,last=0,readtime=0,gputime=0,overlap=0,peakreads=0,peakframes=0,events=0,gpubatches=0,gpujobs=0,peakgpu=0,controlbatches=0,maxcontrolbatch=0,pressureflushes=0;
 U pref_frames=0;const U fair_pref_limit=std::min(U(64*qids.size()),U(std::max(1,frames/8)));
 bool busy=false,scheduled=false;int read_cursor=0,gpu_cursor=0,done=0;
 auto account=[&]{U dt=e.now().value-last;if(credit)readtime+=dt;if(busy)gputime+=dt;if(credit&&busy)overlap+=dt;last=e.now().value;};
 std::function<void()>pump,schedule;std::function<void(int,WaveInfo)>accept;
 auto release=[&](R r){need(freeframes.insert(r->frame).second,"double frame release");};
 auto clean=[&](std::deque<R>&queue,int state,bool required){while(!queue.empty()&&(queue.front()->state!=state||queue.front()->required!=required))queue.pop_front();};
 auto clean_read=[&](std::deque<R>&queue,bool urgent){while(!queue.empty()&&(queue.front()->state!=0||queue.front()->urgent!=urgent))queue.pop_front();};
 schedule=[&]{if(!scheduled){scheduled=true;e.schedule_at(Tick{e.now().value+1},EventPhase::Completion,[&]{scheduled=false;pump();});}};
 accept=[&](int slot,WaveInfo w){auto&q=qs[slot];need(!q.remaining&&q.waveScored.empty()&&q.specScored.empty(),"uncommitted work before navigation");
  gpu_use(slot);need(gpu_pending_spec()==0,"GPU uncommitted speculation before navigation");
  if(w.done){if(replay&&(mode==13||mode==14))need(q.checkpoint==checkpoint_input[q.qi].size(),"unfinished checkpoints");int pages;gpu_answer(q.ids,&q.hits,&pages);need(U(pages)==q.mandatory_scored+q.spec_scored,"GPU cache count mismatch");q.finish=e.now().value;q.phase=5;++done;
   for(auto&kv:q.requests){R r=kv.second;if(r->state==0){need(!r->required,"cancelled demand");r->state=7;++q.cancelled;record("cancel",slot,r->page,0);}else if(r->state==3){need(!r->required,"discarded demand");r->state=7;++q.discarded;if(mode>=6){need(pref_frames>0,"pref frame underflow");--pref_frames;}release(r);record("discard",slot,r->page,r->id);}}
   q.activePref.clear();record("query_done",slot,0,0,q.reads);audit_pages("terminal",slot,w.round,0,{});return;
  }
  std::vector<I>ps(w.n);if(w.n)gpu_pages(ps.data());need(w.nd>=0&&w.nd<=w.n,"invalid demand prefix");
  std::sort(ps.begin(),ps.begin()+w.nd);std::sort(ps.begin()+w.nd,ps.end());need(std::set<I>(ps.begin(),ps.end()).size()==ps.size(),"duplicate proposal");
  audit_pages("control",slot,w.round,w.nd,ps);
  if(mode>=2)gpu_demand_wave(w.nd);
  int required=mode>=2?w.nd:w.n;q.remaining=required;q.demanded+=w.nd;q.proposed+=w.n-w.nd;
  if(required){++q.rounds;q.phase=2;record("wave_known",slot,q.rounds,0,required);}else q.phase=1;
  std::set<I>canon(ps.begin(),ps.end());U hash=1469598103934665603ull;for(I p:canon)hash=(hash^p)*1099511628211ull;if(required)q.hashes.push_back(hash);
  for(int j=0;j<w.n;j++){I p=ps[j];bool mandatory=mode<2||j<w.nd;auto it=q.requests.find(p);if(mode>=6&&it!=q.requests.end()&&it->second->state==7){q.requests.erase(it);it=q.requests.end();++q.rereads;}
   if(it!=q.requests.end()){
    R r=it->second;if(!mandatory)continue;
    need(mode>=2&&!r->required&&r->state<=3,"bad promotion/duplicate demand");if(mode>=6){if(r->state>=1){need(pref_frames>0,"promotion frame underflow");--pref_frames;}q.ready_hits+=r->state==3;q.inflight_hits+=r->state==1||r->state==2;}r->expired=false;r->held=false;r->required=true;r->urgent=true;q.activePref.erase(p);++q.promoted;record("promote",slot,p,r->id,r->state);
    if(r->state==0)q.todoD.push_back(r);if(r->state==3)q.readyD.push_back(r);continue;
   }
   if(!mandatory&&q.activePref.size()>=64){++q.rejected;record("reject",slot,p,0);continue;}
   R r=std::make_shared<Request>();r->slot=slot;r->page=p;r->required=mandatory;r->urgent=j<w.nd;r->origin_pref=j>=w.nd;q.requests[p]=r;
   if(r->urgent)q.todoD.push_back(r);else q.todoP.push_back(r);if(!mandatory){q.activePref.insert(p);q.peakPref=std::max(q.peakPref,int(q.activePref.size()));}
  }
  // Predictions have one navigation lookahead. Promote demands above before retiring misses.
  if(mode>=6){for(auto&kv:q.requests){auto r=kv.second;if(r->required||r->state>=4)continue;
   r->expired=true;if(r->state==0){r->state=7;++q.cancelled;q.activePref.erase(r->page);record("cancel",slot,r->page,0);}
   else if(r->state==3){r->state=7;++q.discarded;need(pref_frames>0,"expiry frame underflow");--pref_frames;q.activePref.erase(r->page);release(r);record("discard",slot,r->page,r->id);}
  }}
 };
 auto fire_checkpoints=[&](int slot){auto&q=qs[slot];if(mode!=13&&mode!=14)return;auto&cs=checkpoint_input[q.qi];while(q.checkpoint<cs.size()){auto&cp=cs[q.checkpoint];if(cp.wave>q.rounds)break;need(cp.wave==q.rounds,"late checkpoint");bool ready=true;for(I p:cp.need)if(!q.scored_trace.count(p)){ready=false;break;}if(!ready)break;++q.checkpoint;++q.checkpoints_fired;record("checkpoint",slot,q.rounds,q.checkpoint,cp.pages.size());
 if(mode==14){for(I p:cp.pages)if(!q.requests.count(p))q.ideal_cache.insert(p);continue;}
 int proposed=0;for(I p:cp.pages){if(q.requests.count(p)||q.attempted_trace.count(p))continue;if(proposed==64)break;++proposed;q.attempted_trace.insert(p);++q.proposed;if(q.activePref.size()>=64){++q.rejected;record("reject",slot,p,0);continue;}R r=std::make_shared<Request>();r->slot=slot;r->page=p;r->origin_pref=true;q.requests[p]=r;q.activePref.insert(p);q.peakPref=std::max(q.peakPref,int(q.activePref.size()));q.todoP.push_back(r);record("fresh_propose",slot,p,0);}
 }};
 auto read_complete=[&](R r){auto&q=qs[r->slot];need(r->state==1&&credit>0,"read underflow/state");account();--credit;r->state=2;record("read_done",r->slot,r->page,r->id);
  write_cache((1ull<<30)+(r->id-1)*4096,[&,r]{auto&q=qs[r->slot];need(r->state==2,"bad HBM state");r->state=3;record("frame_ready",r->slot,r->page,r->id);
   if(q.phase==5||(r->expired&&!r->required)){need(!r->required,"late mandatory completion");q.activePref.erase(r->page);r->state=7;++q.discarded;if(mode>=6){need(pref_frames>0,"late frame underflow");--pref_frames;}q.read_after_return+=q.phase==5;release(r);record("discard",r->slot,r->page,r->id);}
   else if(r->required)q.readyD.push_back(r);else q.readyP.push_back(r);schedule();});schedule();};
 pump=[&]{
  while(!freeframes.empty()){
   bool demand=false;for(auto&q:qs){clean_read(q.todoD,true);if(!q.todoD.empty()&&q.phase!=5)demand=true;}
   int slot=-1;bool take_demand=demand;
   for(int j=0;j<B;j++){int candidate=(read_cursor+j)%B;auto&q=qs[candidate];if(q.phase==5)continue;
    if(fair){clean_read(q.todoP,false);if(!q.todoD.empty()){slot=candidate;take_demand=true;break;}if(!q.todoP.empty()&&pref_frames<fair_pref_limit){slot=candidate;take_demand=false;break;}}
    else if(demand){if(!q.todoD.empty()){slot=candidate;break;}}else{clean_read(q.todoP,false);if(!q.todoP.empty()){slot=candidate;break;}}
   }
   if(slot<0)break;read_cursor=(slot+1)%B;auto&q=qs[slot];auto&queue=take_demand?q.todoD:q.todoP;R r=queue.front();queue.pop_front();need(r->state==0,"double issue");
   if(!r->required&&mode>=6){++pref_frames;if(fair&&demand){++q.fair_grants;record("fair_grant",slot,r->page,0,pref_frames);}}
   r->state=1;r->id=serial++;r->frame=*freeframes.begin();freeframes.erase(r->frame);++q.reads;if(r->origin_pref)++q.pref_reads;
   if(mode==15||(mode==14&&q.ideal_cache.count(r->page))){need(r->required,"ideal non-demand allocation");++ideal_count;++reads;++q.ideal_hits;r->state=3;q.readyD.push_back(r);record("ideal_ready",slot,r->page,r->id);continue;}
   hbfsim::physical::PhysicalRequest request;request.id=std::to_string(r->id);request.tier=hbfsim::physical::Tier::HBF;request.op=hbfsim::physical::Op::Read;request.arrival_ns=double(e.now().value)/1000.;request.addr=U(r->page)*4096;request.bytes=4096;request.trace.retain_completion_diagnostics=false;
   auto receipt=hbf.issue(request);need(receipt.logical_bytes==4096&&receipt.finish_ns>=request.arrival_ns,"bad HBF receipt");
   account();++credit;++reads;peakreads=std::max(peakreads,credit);peakframes=std::max(peakframes,U(frames-freeframes.size()));record("read_issue",slot,r->page,r->id,r->required?1:0);
   U delay=(!r->required&&getenv("TEST_PREF_DELAY_PS"))?std::strtoull(getenv("TEST_PREF_DELAY_PS"),nullptr,10):0;
   e.schedule_at(Tick{U(std::ceil(receipt.finish_ns*1000.))+delay},EventPhase::Completion,[&,r]{read_complete(r);});
  }
  if(busy||done==B)return;
  bool init=false;for(auto&q:qs)if(q.phase==0){init=true;break;}
  std::vector<int>cs,query_ids;
  for(int j=0;j<B;j++){int slot=(gpu_cursor+j)%B;if(qs[slot].phase==(init?0:1)){cs.push_back(slot);query_ids.push_back(qs[slot].qi);}}
  if(!cs.empty()){
   std::vector<WaveInfo>waves(cs.size());U dt=ticks(gpu_control_batch(init,cs.size(),cs.data(),query_ids.data(),policy,waves.data()));gpu_cursor=(cs.back()+1)%B;
   account();busy=true;++controlbatches;maxcontrolbatch=std::max(maxcontrolbatch,U(cs.size()));record("control_batch_start",-1,0,controlbatches,cs.size());
   for(int slot:cs){qs[slot].control+=dt;qs[slot].phase=4;record("control_start",slot,qs[slot].rounds,0,dt);}
   e.schedule_at(Tick{e.now().value+dt},EventPhase::Completion,[&,cs,waves]{account();busy=false;for(int j=0;j<(int)cs.size();j++){int slot=cs[j];record("control_done",slot,qs[slot].rounds,0);accept(slot,waves[j]);}record("control_batch_done",-1,0,controlbatches);schedule();});return;
  }
  bool pressure=freeframes.empty()&&!credit&&!hbmpending;
  auto normal_ready=[&](Query&q){clean(q.readyD,3,true);return q.phase==2&&!q.readyD.empty()&&(q.readyD.size()>=U(batch)||q.readyD.size()==q.remaining);};
  int normal_count=0,partial_count=0;for(auto&q:qs){if(normal_ready(q))++normal_count;else if(q.phase==2&&!q.readyD.empty())++partial_count;}
  bool defer_partial=normal_first&&pressure&&normal_count>0;
  auto demand_ready=[&](Query&q){return normal_ready(q)||(pressure&&!defer_partial&&q.phase==2&&!q.readyD.empty());};
  int kind=2;for(auto&q:qs)if(demand_ready(q))kind=0;for(auto&q:qs)if(q.phase==3)kind=1;
  if(kind==0&&pressure)record("pressure_choice",-1,normal_count,partial_count,defer_partial);
  std::vector<int>slots,sizes,mandatory_sizes;std::vector<std::vector<R>>jobs,joined;std::vector<std::vector<I>>pages;
  for(int j=0;j<B;j++){int slot=(gpu_cursor+j)%B;auto&q=qs[slot];bool eligible=false;
   if(kind==1)eligible=q.phase==3;else if(kind==0)eligible=demand_ready(q);else{std::erase_if(q.readyP,[](const R&r){return r->state!=3||r->required;});eligible=mode>=2&&mode<6&&q.phase==2&&!q.readyP.empty()&&(q.readyP.size()>=32||pressure);}
   if(!eligible)continue;slots.push_back(slot);jobs.emplace_back();joined.emplace_back();pages.emplace_back();q.phase=4;
   if(kind==1){need(!q.remaining,"early merge");joined.back()=q.specScored;gpu_use(slot);need(gpu_pending_spec()==int(q.specScored.size()),"speculative visibility mismatch");}
   else{auto&queue=kind==0?q.readyD:q.readyP;int cap=kind==0?batch:64;
    while(!queue.empty()&&pages.back().size()<U(cap)){R r=queue.front();queue.pop_front();if(r->state!=3||r->required!=(kind==0))continue;r->state=4;jobs.back().push_back(r);pages.back().push_back(r->page);}
    need(!pages.back().empty(),"empty score job");if(kind==2)++q.opportunistic_jobs;if(kind==0&&pressure)++pressureflushes;
   }
   mandatory_sizes.push_back(pages.back().size());
   if(mode>=3&&mode<6&&kind==0){
    // Snapshot ready pages without waiting, reducing neither the demand prefix nor its admission priority.
    std::erase_if(q.readyP,[](const R&r){return r->state!=3||r->required;});int appended=0;
    while(!q.readyP.empty()&&appended<64){R r=q.readyP.front();q.readyP.pop_front();need(r->state==3&&!r->required,"invalid piggyback");r->state=4;jobs.back().push_back(r);pages.back().push_back(r->page);++appended;}
    if(appended){++q.piggyback_jobs;q.piggyback_pages+=appended;record("piggyback_snapshot",slot,mandatory_sizes.back(),0,appended);}
   }
   sizes.push_back(pages.back().size());
  }
  if(slots.empty())return;gpu_cursor=(slots.back()+1)%B;
  std::vector<const I*>ptrs;for(auto&ps:pages)ptrs.push_back(ps.data());std::vector<Timing>timing(slots.size());std::vector<double>completion(slots.size());
  int gpu_kind=(mode>=6&&kind==0&&!replay)?(mode==12?6:(fused?5:4)):((mode>=3&&mode<6&&kind==0)?3:kind);double span=gpu_batch(gpu_kind,slots.size(),slots.data(),ptrs.data(),sizes.data(),timing.data(),completion.data(),mandatory_sizes.data());U gpu_duration=ticks(span),duration=gpu_duration;
  // Measure the actual CPU mapped-signal read and packet normalization. Extend
  // the event service (never subtract it afterwards), identically for old/new.
  std::vector<FreshInfo>signals(slots.size());std::vector<std::set<I>>packets(slots.size());std::vector<U>notify_cost(slots.size()),notify_finish(slots.size());U notify_available=0;
  for(int j=0;j<(int)slots.size();j++){if(mode>=6&&kind==0&&!replay){auto t=std::chrono::steady_clock::now();gpu_fresh(slots[j],&signals[j]);for(auto p:signals[j].pages)if(p!=0xffffffff)packets[j].insert(p);notify_cost[j]=ticks(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count());notify_available=std::max(notify_available,ticks(completion[j]))+notify_cost[j];notify_finish[j]=notify_available;}else notify_finish[j]=ticks(completion[j]);}
  duration=std::max(duration,notify_available);
  account();busy=true;++gpubatches;gpujobs+=slots.size();peakgpu=std::max(peakgpu,U(slots.size()));record("gpu_batch_start",-1,gpu_kind,gpubatches,slots.size());record("gpu_measured_span",-1,gpu_kind,gpubatches,gpu_duration);
  for(int j=0;j<(int)slots.size();j++){int slot=slots[j];auto&q=qs[slot];record("gpu_child_span",slot,kind,0,ticks(completion[j]));U dt=notify_finish[j];need(dt<=duration+10000,"GPU child beyond batch");dt=std::min(dt,duration);
   if(kind!=1){q.score+=ticks(timing[j].score_us);for(auto&r:jobs[j])record(!r->required?"spec_score_start":"score_start",slot,r->page,r->id,dt);}
   else{if(mode==7){for(auto&kv:q.requests){auto r=kv.second;if(r->held&&r->state==0){r->held=false;q.todoP.push_back(r);}}schedule();}q.merge+=ticks(timing[j].merge_us);record("merge_start",slot,q.rounds,0,joined[j].size());}
   FreshInfo fi=signals[j];if(mode>=6&&kind==0&&!replay){q.host_notify+=notify_cost[j];q.signal_cost+=ticks(std::max(0.,timing[j].span_us-timing[j].score_us))+notify_cost[j];record("host_notify_service",slot,q.rounds,0,notify_cost[j]);}
   e.schedule_at(Tick{e.now().value+dt},EventPhase::Completion,[&,slot,kind,fi,packet=packets[j],rs=jobs[j],js=joined[j]]{auto&q=qs[slot];
    if(kind!=1){for(R r:rs){need(r->state==4,"score state mismatch");r->state=5;release(r);
      if(r->required){need(q.remaining>0,"demand underflow");--q.remaining;++q.mandatory_scored;q.waveScored.push_back(r);record("score_done",slot,r->page,r->id);}
      else{++q.spec_scored;q.specScored.push_back(r);record("spec_score_done",slot,r->page,r->id);}}
     if(mode>=6&&kind==0&&!replay){
      ++q.signals;q.notifications+=(!fused||fi.source!=0xffffffff);std::vector<I>signalpages;for(auto r:rs)signalpages.push_back(r->page);audit_pages("score_batch",slot,q.rounds,fi.source,signalpages);
      std::set<I>proposal=packet;
      audit_pages("fresh_signal",slot,q.rounds,fi.source,std::vector<I>(proposal.begin(),proposal.end()));q.proposed+=proposal.size();
      for(auto p:proposal){if(q.requests.count(p))continue;if(q.activePref.size()>=64){++q.rejected;record("reject",slot,p,0);continue;}
       R r=std::make_shared<Request>();r->slot=slot;r->page=p;r->origin_pref=true;r->held=mode==7;q.requests[p]=r;q.activePref.insert(p);q.peakPref=std::max(q.peakPref,int(q.activePref.size()));
       if(!r->held)q.todoP.push_back(r);record("fresh_propose",slot,p,0,fi.source);
       if(ledger){U allD=0,ownD=0;for(int z=0;z<B;z++)for(auto d:qs[z].todoD)if(d->state==0&&d->urgent){++allD;if(z==slot)++ownD;}record("admission_snapshot",slot,freeframes.size(),allD,ownD);}
      }
     }
     if(replay){for(R r:rs)if(r->required)q.scored_trace.insert(r->page);fire_checkpoints(slot);}
     q.phase=q.remaining?2:3;
    }else{
     need(js.size()==q.specScored.size(),"changed join snapshot");std::vector<I>committed;
     for(R r:q.waveScored){need(r->state==5&&r->required,"bad demand commit");r->state=6;committed.push_back(r->page);record("commit",slot,r->page,r->id,0);}
     int nd=committed.size();
     for(R r:js){need(r->state==5&&!r->required,"bad spec commit");r->state=6;q.activePref.erase(r->page);++q.spec_committed;committed.push_back(r->page);record("commit",slot,r->page,r->id,1);}
     audit_pages("commit",slot,q.rounds,nd,committed);q.waveScored.clear();q.specScored.clear();record("merge_done",slot,q.rounds,0);q.phase=1;
    }schedule();});
  }
  e.schedule_at(Tick{e.now().value+duration},EventPhase::Completion,[&,kind]{account();busy=false;record("gpu_batch_done",-1,kind,gpubatches);schedule();});
 };
 schedule();while(e.run_next())++events;account();need(done==B&&!busy&&!credit&&!hbmpending&&!pref_frames&&freeframes.size()==U(frames),"unfinished burst/drain");need(hbf.stats().page_reads==reads-ideal_count&&hbmbytes==(reads-ideal_count)*4096,"physical byte conservation");
 U makespan=0;double avg=0;for(auto&q:qs){makespan=std::max(makespan,q.finish);avg+=double(q.finish)/B;for(auto&kv:q.requests)need(kv.second->state==6||kv.second->state==7,"request not retired");}
 for(auto&q:qs){out<<std::setprecision(15)<<"{\"pressure_normal_first\":"<<normal_first<<",\"B\":"<<B<<",\"burst\":"<<burst<<",\"query\":"<<q.qi<<",\"mode\":"<<mode<<",\"arrival_ps\":0,\"latency_ps\":"<<q.finish<<",\"batch_end_ps\":"<<makespan<<",\"device_drain_ps\":"<<e.now().value<<",\"pages\":"<<(q.reads-q.ideal_hits)<<",\"ideal_hits\":"<<q.ideal_hits<<",\"checkpoints_fired\":"<<q.checkpoints_fired<<",\"demand_pages\":"<<q.demanded<<",\"rounds\":"<<q.rounds<<",\"recall\":"<<q.hits/10.<<",\"score_ps\":"<<q.score<<",\"merge_ps\":"<<q.merge<<",\"control_ps\":"<<q.control<<",\"host_notify_ps\":"<<q.host_notify<<",\"notifications\":"<<q.notifications<<",\"fair_grants\":"<<q.fair_grants<<",\"signals\":"<<q.signals<<",\"signal_cost_ps\":"<<q.signal_cost<<",\"ready_hits\":"<<q.ready_hits<<",\"inflight_hits\":"<<q.inflight_hits<<",\"rereads\":"<<q.rereads<<",\"proposed\":"<<q.proposed<<",\"pref_reads\":"<<q.pref_reads<<",\"promoted\":"<<q.promoted<<",\"cancelled\":"<<q.cancelled<<",\"discarded\":"<<q.discarded<<",\"rejected\":"<<q.rejected<<",\"spec_scored\":"<<q.spec_scored<<",\"spec_committed\":"<<q.spec_committed<<",\"mandatory_scored\":"<<q.mandatory_scored<<",\"read_after_return\":"<<q.read_after_return<<",\"opportunistic_jobs\":"<<q.opportunistic_jobs<<",\"piggyback_jobs\":"<<q.piggyback_jobs<<",\"piggyback_pages\":"<<q.piggyback_pages<<",\"peak_speculative\":"<<q.peakPref<<",\"ids\":[";for(int j=0;j<10;j++)out<<(j?",":"")<<q.ids[j];out<<"],\"wave_hashes\":[";for(int j=0;j<(int)q.hashes.size();j++)out<<(j?",":"")<<q.hashes[j];out<<"]}\n";}
 out.flush();summary<<std::setprecision(15)<<"{\"pressure_normal_first\":"<<normal_first<<",\"B\":"<<B<<",\"burst\":"<<burst<<",\"mode\":"<<mode<<",\"mean_response_ps\":"<<avg<<",\"batch_end_ps\":"<<makespan<<",\"device_drain_ps\":"<<e.now().value<<",\"reads\":"<<(reads-ideal_count)<<",\"ideal_hits\":"<<ideal_count<<",\"GPU_busy_ps\":"<<gputime<<",\"HBF_outstanding_ps\":"<<readtime<<",\"overlap_ps\":"<<overlap<<",\"global_frames\":"<<frames<<",\"peak_frames\":"<<peakframes<<",\"peak_inflight_pages\":"<<peakreads<<",\"gpu_batches\":"<<gpubatches<<",\"gpu_jobs\":"<<gpujobs<<",\"max_gpu_batch_queries\":"<<peakgpu<<",\"control_batches\":"<<controlbatches<<",\"max_control_batch_queries\":"<<maxcontrolbatch<<",\"pressure_flushes\":"<<pressureflushes<<",\"events\":"<<events<<",\"simulator_wall_s\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-startwall).count()<<"}\n";summary.flush();std::cerr<<"DONE B="<<B<<" burst="<<burst<<" mode="<<mode<<" mean_ms="<<avg/1e9<<" batch_ms="<<makespan/1e9<<" drain_ms="<<e.now().value/1e9<<"\n";
}
int main(int argc,char**argv){try{
 need(argc==7,"cosim B q0 q1 mode0 mode1 outputprefix");int B=atoi(argv[1]),q0=atoi(argv[2]),q1=atoi(argv[3]),m0=atoi(argv[4]),m1=atoi(argv[5]);need(B==1||B==8,"B1/B8 only");need(m0>=0&&m1<=15&&m1>=m0,"bad modes");load_checkpoints(B);gpu_create_slots(B);gpu_mode(0);
 for(int slot=0;slot<B;slot++)for(int k:{0,8}){gpu_use(slot);auto w=gpu_begin(48+slot,k);while(!w.done){if(w.n){gpu_take(nullptr,w.n);gpu_finalize();}w=gpu_next();}}
 std::string prefix=argv[6];trace_prefix=prefix;std::ofstream out(prefix+".jsonl"),summary(prefix+"-bursts.jsonl"),audit(prefix+"-waves.jsonl");
 int frames=getenv("TEST_FRAMES")?atoi(getenv("TEST_FRAMES")):8192;int batch=getenv("TEST_BATCH")?atoi(getenv("TEST_BATCH")):1024;
 if(getenv("FULL_WARM")){std::ofstream wo(prefix+"-warm.jsonl"),wb(prefix+"-warm-bursts.jsonl"),wa;std::vector<int>ids;for(int j=0;j<B;j++)ids.push_back(48+j);for(int m=m0;m<=m1;m++)if(m==0||m==13||m==14||m==15)run(ids,m,frames,batch,-1,wo,wb,wa,false);}
 need((q1-q0)%B==0,"partial burst");int order=getenv("ORDER_SEED")?atoi(getenv("ORDER_SEED")):0;
 for(int start=q0;start<q1;start+=B){std::vector<int>ids;for(int j=0;j<B;j++)ids.push_back(start+j);std::vector<int>modes;for(int m=m0;m<=m1;m++)if(m==0||m==13||m==14||m==15)modes.push_back(m);int burst=(start-q0)/B;std::rotate(modes.begin(),modes.begin()+((burst+order)%modes.size()),modes.end());if(order%2)std::reverse(modes.begin(),modes.end());for(int m:modes)run(ids,m,frames,batch,burst,out,summary,audit,start==q0||getenv("TRACE_ALL"));}
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<"\n";return 2;}}
