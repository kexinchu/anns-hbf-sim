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
struct Task{int slot;I page;U id,ready,frame;};
struct Query{int qi,phase=0; // 0 init,1 control,2 waiting,3 merging,4 active,5 done
 std::deque<I>todo;std::deque<Task>ready;std::set<I>known,scored;std::vector<U>hashes;
 U pending=0,pending_hbm=0,remaining=0,reads=0,demanded=0,rounds=0,finish=0,score=0,merge=0,control=0;I ids[10];int hits=0;int metrics[2]={};};
void run(const std::vector<int>&qids,int extra,int frames,int batch,int burst,std::ofstream&out,std::ofstream&summary,bool ledger){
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


 std::vector<Query>qs(qids.size());for(int i=0;i<(int)qids.size();i++)qs[i].qi=qids[i];int B=qs.size();
 std::ofstream log;if(ledger)log.open("ledger-b"+std::to_string(B)+"-q"+std::to_string(qids[0])+"-k"+std::to_string(extra)+".jsonl");
 auto record=[&](const char*event,int slot,U page,U id,U value=0){if(ledger)log<<"{\"event\":\""<<event<<"\",\"t_ps\":"<<e.now().value<<",\"slot\":"<<slot<<",\"page\":"<<page<<",\"id\":"<<id<<",\"value\":"<<value<<"}\n";};
 std::set<U>freeframes;for(int i=0;i<frames;i++)freeframes.insert(i);
 U credit=0,reads=0,serial=1,last=0,readtime=0,gputime=0,overlap=0,peakreads=0,peakframes=0,events=0,gpubatches=0,gpujobs=0,peakgpu=0,controlbatches=0,maxcontrolbatch=0;
 bool busy=false,scheduled=false;int read_cursor=0,gpu_cursor=0,done=0;
 auto account=[&]{U dt=e.now().value-last;if(credit)readtime+=dt;if(busy)gputime+=dt;if(credit&&busy)overlap+=dt;last=e.now().value;};
 std::function<void()>pump,schedule;std::function<void(int,WaveInfo)>accept;
 schedule=[&]{if(!scheduled){scheduled=true;e.schedule_at(Tick{e.now().value+1},EventPhase::Completion,[&]{scheduled=false;pump();});}};
 accept=[&](int slot,WaveInfo w){auto&q=qs[slot];need(!q.remaining&&q.todo.empty()&&q.ready.empty()&&!q.pending&&!q.pending_hbm,"early wave");
  if(w.done){gpu_use(slot);int pages;gpu_answer(q.ids,&q.hits,&pages);gpu_metrics(q.metrics);need(U(pages)==q.reads,"answer page mismatch");q.finish=e.now().value;q.phase=5;++done;record("query_done",slot,0,0,q.reads);return;}
  if(!w.n){q.phase=1;return;}gpu_use(slot);std::vector<I>ps(w.n);gpu_pages(ps.data());need(w.nd>=0&&w.nd<=w.n,"demand count");std::sort(ps.begin(),ps.begin()+w.nd);std::sort(ps.begin()+w.nd,ps.end());std::set<I>unique(ps.begin(),ps.end());need(unique.size()==ps.size(),"duplicate wave");
  U hash=1469598103934665603ull;for(I p:unique)hash=(hash^p)*1099511628211ull;q.hashes.push_back(hash);
  q.remaining=w.n;q.demanded+=w.nd;++q.rounds;q.phase=2;record("wave_known",slot,q.rounds,0,w.n);
  for(I p:ps){need(p<3333334&&q.known.insert(p).second,"repeat page");q.todo.push_back(p);}
 };
 auto read_complete=[&](Task t){auto&q=qs[t.slot];need(q.pending>0&&credit>0,"read underflow");account();--credit;--q.pending;++q.pending_hbm;record("read_done",t.slot,t.page,t.id);
  write_cache((1ull<<30)+(t.id-1)*4096,[&,t]{auto&q=qs[t.slot];need(q.pending_hbm>0,"HBM underflow");--q.pending_hbm;Task v=t;v.ready=e.now().value;q.ready.push_back(v);record("frame_ready",t.slot,t.page,t.id);schedule();});schedule();};
 pump=[&]{
  // One global finite pool. Round-robin page admission across queries, demand
  // before extras within each query's frozen wave. All arrivals are at t=0.
  while(!freeframes.empty()){
   int slot=-1;for(int j=0;j<B;j++){int s=(read_cursor+j)%B;if(!qs[s].todo.empty()){slot=s;break;}}
   if(slot<0)break;read_cursor=(slot+1)%B;auto&q=qs[slot];I page=q.todo.front();q.todo.pop_front();
   Task t{slot,page,serial++,0,*freeframes.begin()};freeframes.erase(t.frame);++q.pending;++q.reads;
   hbfsim::physical::PhysicalRequest r;r.id=std::to_string(t.id);r.tier=hbfsim::physical::Tier::HBF;r.op=hbfsim::physical::Op::Read;r.arrival_ns=double(e.now().value)/1000.;r.addr=U(page)*4096;r.bytes=4096;r.trace.retain_completion_diagnostics=false;
   auto receipt=hbf.issue(r);need(receipt.logical_bytes==4096&&receipt.finish_ns>=r.arrival_ns,"HBF receipt");
   account();++credit;++reads;peakreads=std::max(peakreads,credit);peakframes=std::max(peakframes,U(frames-freeframes.size()));record("read_issue",slot,page,t.id);
   e.schedule_at(Tick{U(std::ceil(receipt.finish_ns*1000.))},EventPhase::Completion,[&,t]{read_complete(t);});
  }
  if(busy||done==B)return;
  // Batch every currently ready query's exact navigation in one CUDA DAG;
  // pack query states into one host transfer instead of per-query sync loops.
  bool init=false;for(auto&q:qs)if(q.phase==0){init=true;break;}
  std::vector<int>control_slots,query_ids;
  for(int j=0;j<B;j++){int slot=(gpu_cursor+j)%B;if(qs[slot].phase==(init?0:1)){control_slots.push_back(slot);query_ids.push_back(qs[slot].qi);}}
  if(!control_slots.empty()){
   std::vector<WaveInfo>waves(control_slots.size());U dt=ticks(gpu_control_batch(init,control_slots.size(),control_slots.data(),query_ids.data(),extra,waves.data()));
   gpu_cursor=(control_slots.back()+1)%B;account();busy=true;++controlbatches;maxcontrolbatch=std::max(maxcontrolbatch,U(control_slots.size()));record("control_batch_start",-1,0,controlbatches,control_slots.size());
   for(int slot:control_slots){qs[slot].control+=dt;qs[slot].phase=4;record("control_start",slot,qs[slot].rounds,0,dt);}
   e.schedule_at(Tick{e.now().value+dt},EventPhase::Completion,[&,control_slots,waves]{account();busy=false;for(int j=0;j<(int)control_slots.size();j++){int slot=control_slots[j];record("control_done",slot,qs[slot].rounds,0);accept(slot,waves[j]);}record("control_batch_done",-1,0,controlbatches);schedule();});return;
  }
  int kind=0;for(auto&q:qs)if(q.phase==3){kind=1;break;}
  std::vector<int>slots,sizes;std::vector<std::vector<Task>>tasks;std::vector<std::vector<I>>pages;
  for(int j=0;j<B;j++){int slot=(gpu_cursor+j)%B;auto&q=qs[slot];bool tail=q.todo.empty()&&!q.pending&&!q.pending_hbm;
   if(kind==1?q.phase!=3:(q.phase!=2||q.ready.empty()||(q.ready.size()<U(batch)&&!tail)))continue;
   slots.push_back(slot);tasks.emplace_back();pages.emplace_back();q.phase=4;
   if(kind==0){while(!q.ready.empty()&&pages.back().size()<U(batch)){Task t=q.ready.front();q.ready.pop_front();need(t.ready<=e.now().value&&!q.scored.count(t.page),"early/duplicate score");tasks.back().push_back(t);pages.back().push_back(t.page);}}
   else need(!q.remaining&&!q.pending&&!q.pending_hbm&&q.ready.empty()&&q.todo.empty(),"early merge");
   sizes.push_back(pages.back().size());
  }
  if(slots.empty())return;gpu_cursor=(slots.back()+1)%B;
  std::vector<const I*>ptrs;for(auto&ps:pages)ptrs.push_back(ps.data());std::vector<Timing>timing(slots.size());std::vector<double>completion(slots.size());
  double span=gpu_batch(kind,slots.size(),slots.data(),ptrs.data(),sizes.data(),timing.data(),completion.data());U duration=ticks(span);
  account();busy=true;++gpubatches;gpujobs+=slots.size();peakgpu=std::max(peakgpu,U(slots.size()));record("gpu_batch_start",-1,kind,gpubatches,slots.size());
  for(int j=0;j<(int)slots.size();j++){int slot=slots[j];auto&q=qs[slot];U dt=ticks(completion[j]);need(dt<=duration+10000,"GPU completion beyond batch");dt=std::min(dt,duration);
   if(kind==0){q.score+=ticks(timing[j].score_us);for(auto&t:tasks[j])record("score_start",slot,t.page,t.id,dt);}
   else{q.merge+=ticks(timing[j].merge_us);record("merge_start",slot,q.rounds,0,dt);}
   e.schedule_at(Tick{e.now().value+dt},EventPhase::Completion,[&,slot,kind,ts=tasks[j]]{auto&q=qs[slot];
    if(kind==0){for(auto&t:ts){need(q.scored.insert(t.page).second&&freeframes.insert(t.frame).second&&q.remaining>0,"score/frame conservation");--q.remaining;record("score_done",slot,t.page,t.id);}q.phase=q.remaining?2:3;}
    else{record("merge_done",slot,q.rounds,0);q.phase=1;}schedule();});
  }
  e.schedule_at(Tick{e.now().value+duration},EventPhase::Completion,[&]{account();busy=false;record("gpu_batch_done",-1,0,gpubatches);schedule();});
 };
 schedule();while(e.run_next())++events;account();need(done==B&&!busy&&!credit&&!hbmpending&&freeframes.size()==U(frames),"unfinished burst");need(hbf.stats().page_reads==reads&&hbmbytes==reads*4096,"shared device byte accounting");
 U makespan=0;double avg=0;for(auto&q:qs){makespan=std::max(makespan,q.finish);avg+=double(q.finish)/B;}
 for(auto&q:qs){out<<std::setprecision(15)<<"{\"batch_size\":"<<B<<",\"burst\":"<<burst<<",\"query\":"<<q.qi<<",\"k\":"<<extra<<",\"arrival_ps\":0,\"latency_ps\":"<<q.finish<<",\"batch_end_ps\":"<<makespan<<",\"pages\":"<<q.reads<<",\"demand_pages\":"<<q.demanded<<",\"rounds\":"<<q.rounds<<",\"recall\":"<<q.hits/10.<<",\"score_ps\":"<<q.score<<",\"merge_ps\":"<<q.merge<<",\"control_ps\":"<<q.control<<",\"pref_expanded\":"<<q.metrics[0]<<",\"pref_referenced\":"<<q.metrics[1]<<",\"ids\":[";for(int j=0;j<10;j++)out<<(j?",":"")<<q.ids[j];out<<"],\"wave_hashes\":[";for(int j=0;j<(int)q.hashes.size();j++)out<<(j?",":"")<<q.hashes[j];out<<"]}\n";}
 out.flush();summary<<std::setprecision(15)<<"{\"batch_size\":"<<B<<",\"burst\":"<<burst<<",\"k\":"<<extra<<",\"mean_response_ps\":"<<avg<<",\"batch_end_ps\":"<<makespan<<",\"reads\":"<<reads<<",\"GPU_busy_ps\":"<<gputime<<",\"HBF_outstanding_ps\":"<<readtime<<",\"overlap_ps\":"<<overlap<<",\"global_frames\":"<<frames<<",\"peak_frames\":"<<peakframes<<",\"peak_inflight_pages\":"<<peakreads<<",\"gpu_batches\":"<<gpubatches<<",\"gpu_jobs\":"<<gpujobs<<",\"max_gpu_batch_queries\":"<<peakgpu<<",\"control_batches\":"<<controlbatches<<",\"max_control_batch_queries\":"<<maxcontrolbatch<<",\"events\":"<<events<<",\"simulator_wall_s\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-startwall).count()<<"}\n";summary.flush();std::cerr<<"DONE B="<<B<<" burst="<<burst<<" k="<<extra<<" mean_ms="<<avg/1e9<<" batch_ms="<<makespan/1e9<<"\n";
}
int main(int argc,char**argv){try{
 need(argc==7,"cosim B q0 q1 k0 k1 outputprefix");int B=atoi(argv[1]),q0=atoi(argv[2]),q1=atoi(argv[3]),k0=atoi(argv[4]),k1=atoi(argv[5]);need(B==1||B==8,"only B1/B8");gpu_create_slots(B);
 // Warm all contexts and score/merge families without model-clock costs.
 for(int slot=0;slot<B;slot++)for(int k:{0,1,7}){gpu_use(slot);auto w=gpu_begin(48+slot,k);while(!w.done){if(w.n){gpu_take(nullptr,w.n);gpu_finalize();}w=gpu_next();}}
 std::vector<int>all;for(int q=q0;q<q1;q++)all.push_back(q);need(all.size()%B==0,"incomplete final burst");std::ofstream out(std::string(argv[6])+".jsonl"),summary(std::string(argv[6])+"-bursts.jsonl");
 need(B==8&&k0==0&&(k1==0||k1==1),"paired runner: B8, order seed0/1");
 std::vector<int>warmids;for(int j=0;j<B;j++)warmids.push_back(48+j);
 std::ofstream wo(std::string(argv[6])+"-warm.jsonl"),wb(std::string(argv[6])+"-warm-bursts.jsonl");
 for(int k:{0,8})run(warmids,k,8192,1024,0,wo,wb,false);
 for(int start=0;start<(int)all.size();start+=B){std::vector<int>ids(all.begin()+start,all.begin()+start+B);std::vector<int>policies=((start/B+k1)%2)?std::vector<int>{8,0}:std::vector<int>{0,8};for(int k:policies)run(ids,k,8192,1024,start/B,out,summary,false);}
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<"\n";return 2;}}
