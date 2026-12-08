// Conditional A/B/C page-dependency replay over existing EventLab + OnlineHbm.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include "online_hbm.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <vector>
#include <map>
#include <set>
#include <deque>
#include <cmath>
#include <memory>
#include <iomanip>
#include <chrono>
using namespace hbf_eventlab;using U=uint64_t;using I=uint32_t;
void need(bool v,const std::string&msg){if(!v)throw std::runtime_error(msg);}
struct Wave{std::vector<I>parents,required,fresh,ids,nav;I demanded;std::vector<float>scores;};
struct Trace{I n,d,degree,L,width,extra;std::vector<Wave>w;I answers[10];double stats[6];};
I word(std::istream&f){I x;f.read((char*)&x,4);need(bool(f),"truncated trace");return x;}
std::vector<I> vec(std::istream&f){I n=word(f);need(n<10000000,"bad trace count");std::vector<I>x(n);f.read((char*)x.data(),4*n);need(bool(f),"truncated vector");return x;}
Trace load(std::string path){std::ifstream f(path,std::ios::binary);need(word(f)==0x50474132,"trace magic");Trace t;t.n=word(f);t.d=word(f);t.degree=word(f);t.L=word(f);t.width=word(f);t.extra=word(f);while(word(f)){Wave w;w.parents=vec(f);w.required=vec(f);w.fresh=vec(f);w.ids=vec(f);w.demanded=word(f);w.scores.resize(w.ids.size());f.read((char*)w.scores.data(),4*w.ids.size());need(bool(f),"truncated scores");w.nav=vec(f);need(w.demanded<=w.nav.size(),"navigation demand count");t.w.push_back(std::move(w));}f.read((char*)t.answers,40);f.read((char*)t.stats,48);need(bool(f)&&f.peek()==EOF,"trace footer");return t;}
struct Cost{std::map<I,U>s,m,c,r,p,d,o;double scale=1;
 U get(const std::map<I,U>&v,I n)const{if(!n)return 0;auto hi=v.lower_bound(n);need(hi!=v.end(),"cost extrapolation forbidden");if(hi==v.begin()||hi->first==n)return U(std::ceil(hi->second*scale));auto lo=std::prev(hi);return U(std::ceil((lo->second+(double(n-lo->first)/(hi->first-lo->first))*(double(hi->second)-lo->second))*scale));}
};
struct Task{int q;I epoch,page;std::vector<I>ids;bool frame;U request=0,issue=0,ready=0;I slot=0;};
struct Query{Trace t;size_t ep=0;int slot=-1;bool active=false,finished=false,control=false,merging=false;U arrival=0,admit=0,finish=0,remaining=0,reads=0,scores=0,peak_cache=0;std::set<I>loaded,scored,admitted;std::deque<Task>todo;};
int main(int argc,char**argv){try{
 need((argc==19),"replay list inverse out ledger concurrency frames overlap costs sense_ps gpu_scale cache_MiB");
 auto wall=std::chrono::steady_clock::now();std::ifstream list(argv[1]);std::vector<Query>q;std::string path;while(std::getline(list,path))if(!path.empty()){Query x;x.t=load(path);q.push_back(std::move(x));}need(!q.empty(),"empty traces");
 std::ifstream invfile(argv[2],std::ios::binary);std::vector<I>inv(q[0].t.n);invfile.read((char*)inv.data(),inv.size()*4);need(bool(invfile)&&invfile.peek()==EOF,"inverse length");
 const U capacity=8ull<<30,cache=std::stoull(argv[11])<<20;int conc=std::stoi(argv[5]),frames=std::stoi(argv[6]);bool overlap=std::stoi(argv[7]);need(conc>0&&frames>0&&frames<=256,"resource limits");U sense=std::stoull(argv[9]);I tile=std::stoul(argv[12]);bool split=std::stoi(argv[13]);U readycap=std::stoull(argv[14]);I goal=std::stoul(argv[15]);U queue_scale=std::stoull(argv[16]);need(goal>0&&goal<=tile,"batch goal");need(readycap>=U(frames),"ready cap below frames");need(tile>0&&tile<=U(frames),"score tile exceeds frames");Cost cost;cost.scale=std::stod(argv[10]);need(cost.scale>=0,"cost scale");std::ifstream cf(argv[8]);char tag;I count;U ps;while(cf>>tag>>count>>ps){need(tag=='S'||tag=='M'||tag=='C'||tag=='R'||tag=='P'||tag=='D'||tag=='O',"cost kind");(tag=='S'?cost.s:tag=='M'?cost.m:tag=='C'?cost.c:tag=='R'?cost.r:tag=='P'?cost.p:tag=='D'?cost.d:cost.o)[count]=ps;}need(!cost.s.empty()&&!cost.m.empty()&&!cost.c.empty(),"missing costs");
 bool early=std::stoi(argv[17]);std::map<std::pair<I,I>,U>lead;std::ifstream lf(argv[18]);I lp,li;U lv;while(lf>>lp>>li>>lv)lead[{lp,li}]=lv;need(!cost.o.empty(),"missing observation cost");
 U maxL=0;for(auto&x:q){need(x.t.n==inv.size()&&x.t.d==q[0].t.d&&x.t.degree==q[0].t.degree,"trace schema mismatch");maxL=std::max(maxL,U(x.t.L));}
 U fixed=((U(inv.size())*8+4095)/4096)*4096,perstate=((U(inv.size())*16+maxL*32+1048576+4095)/4096)*4096;U reserved=fixed+conc*(perstate+cache)+frames*256+readycap*256;need(reserved<=capacity,"HBM total budget exceeded");
 Geometry geo{2,1,16,256,512,0};StaticDeviceDescription desc(geo,{4096,8,false,true},{4096,Tick{100000000},geo.block_group_dlus()});need(U(inv.size()+2)/3*4096<=geo.channel_bytes()*geo.host_channels,"geometry capacity");
 EventQueue e;ExecutionConfiguration ec;ec.core_bytes_per_ns=16;ec.read_dispatch.wait=Tick{0};ec.ucie.accounting=LinkAccounting::PayloadV3;ec.media_timing.sense=Tick{sense};DeviceDriver d(desc,ec,e);RoundRobinInterleaver map(GlobalByteAddress{0},2,geo.channel_bytes(),4096);HostConfiguration hc;hc.max_logical_fragments=0;hc.max_resident_fragments=32768;hc.writes=WriteCommandMode::Burst4096;hc.hints=ReadHintMode::AllRegular;HostDriver h(d,e,map,hc);
 // Sparse initial immutable image at true physical addresses. No address compression.
 std::set<I>image;for(auto&x:q)for(auto&w:x.t.w)for(I p:w.fresh)image.insert(p);
 for(I p:image){need(U(p)*3<inv.size(),"image range");PageData data;for(U j=0;j<64;j++)data[j]=token_for(1,GlobalByteAddress{U(p)*4096+j*64});d.import_initial_page(map.map(GlobalByteAddress{U(p)*4096}),data);}
 std::ofstream out,log;out.exceptions(std::ios::badbit|std::ios::failbit);out.open(argv[3]);log.exceptions(std::ios::badbit|std::ios::failbit);bool logging=std::string(argv[4])!="-";if(logging)log.open(argv[4]);
 auto record=[&](const char*type,int qi,I epoch,I page,U id,U value=0){if(logging)log<<"{\"event\":\""<<type<<"\",\"t\":"<<e.now().value<<",\"q\":"<<qi<<",\"epoch\":"<<epoch<<",\"page\":"<<page<<",\"id\":"<<id<<",\"value\":"<<value<<"}\n";};
 U readactive=0,gpuactive=0,readtime=0,gputime=0,both=0,accounted=0;auto account=[&]{U dt=e.now().value-accounted;if(readactive)readtime+=dt;if(gpuactive)gputime+=dt;if(readactive&&gpuactive)both+=dt;accounted=e.now().value;};
 hbfsim::physical::hbm::HbmConfig mem;mem.capacity_bytes=capacity;mem.refresh_enabled=false;U hbmbusy=0,hbmbytes=0;
 OnlineHbm hbm(mem,65536,[&](U t,std::function<void()>fn){e.schedule_at(Tick{t},EventPhase::Completion,std::move(fn));},[&](U,U a,U b,U bytes){hbmbusy+=b-a;hbmbytes+=bytes;});
 std::map<U,Task>pending;std::deque<Task>ready,publish,retired;std::deque<int>ctrl,merge;std::set<int>free_slots;for(int i=0;i<conc;i++)free_slots.insert(i);size_t nextq=0;U id=1000,inframes=0,peakframes=0,credits=0,peakcredits=0,leases=0,peakleases=0;bool gpu_busy=false,pump_scheduled=false,producer_busy=false;U producerwork=0,reservework=0,publishwork=0,dispatchwork=0,observework=0,polls=0;U retire_count=0,poll_id=0;std::map<I,U>frame_owner;std::set<I>frame_free;for(I i=0;i<I(frames);i++)frame_free.insert(i);size_t rr=0;U scorework=0,mergework=0,controlwork=0;U mediawork=0;std::map<std::pair<U,U>,U>media;
 d.set_trace([&](const DeviceTrace&t){std::string a=t.action;auto k=std::make_pair(U(t.channel),t.identity);if(a=="sense-issue")media[k]=t.at.value;if(a=="sense-finish"){need(media.count(k),"media finish without issue");mediawork+=t.at.value-media.at(k);media.erase(k);}});
 std::function<void()>pump,schedule,admit;std::function<void(int)>start_epoch,finish_task;
 schedule=[&]{if(!pump_scheduled){pump_scheduled=true;e.schedule_at(Tick{e.now().value+1},EventPhase::Completion,[&]{pump_scheduled=false;pump();});}};
 start_epoch=[&](int qi){auto&x=q[qi];need(!x.control&&!x.merging&&x.remaining==0&&x.todo.empty(),"epoch overlap");if(x.ep==x.t.w.size()){x.finished=true;x.active=false;x.finish=e.now().value;record("query_done",qi,x.ep,0,0);need(x.reads==U(x.t.stats[0])&&x.scores==U(x.t.stats[2]),"replay counters disagree");free_slots.insert(x.slot);admit();return;}auto&w=x.t.w[x.ep];for(I v:w.parents){need(v<inv.size()&&x.loaded.count(inv[v]/3)&&x.scored.count(v)&&x.admitted.count(v),"parent used before navigation admission");}x.control=true;ctrl.push_back(qi);record("epoch_known",qi,x.ep,0,0,w.parents.size());schedule();};
 admit=[&]{while(nextq<q.size()&&!free_slots.empty()){int qi=nextq++;auto&x=q[qi];x.active=true;x.slot=*free_slots.begin();free_slots.erase(free_slots.begin());x.admit=e.now().value;record("admit",qi,0,0,0);start_epoch(qi);}};
 finish_task=[&](int qi){auto&x=q[qi];need(x.remaining>0,"task underflow");if(--x.remaining==0){need(x.todo.empty(),"merge before all tasks issued");merge.push_back(qi);x.merging=true;}};
 h.set_completion_handler([&](const GlobalCompletion&r){need(r.result.state==LogicalResult::Success,"HBF read/token failure");U rid=r.result.id.value;need(pending.count(rid),"duplicate read completion");Task task=pending.at(rid);pending.erase(rid);account();--readactive;--credits;record("read_done",task.q,task.epoch,task.page,rid);
 auto&x=q[task.q];need(!x.loaded.count(task.page),"duplicate page load");U cache_index=x.loaded.size();x.loaded.insert(task.page);x.peak_cache=std::max(x.peak_cache,U(x.loaded.size())*4096);need(x.peak_cache<=cache,"per-query cold cache budget exceeded");U addr=fixed+U(x.slot)*(perstate+cache)+perstate+cache_index*4096;
 need(hbm.submit(e.now().value,true,addr,4096,[&,task](U,U){Task t=task;t.ready=e.now().value;record("hbm_visible",t.q,t.epoch,t.page,t.request);publish.push_back(std::move(t));schedule();}),"HBM burst credits exhausted");schedule();});
 pump=[&]{
 if(!retire_count&&!producer_busy&&!gpu_busy&&(overlap||(!credits&&!hbm.resident_bursts()))&&!ready.empty()){
  bool fresh=ready.front().frame;size_t available=0;for(auto&t:ready){if(t.frame!=fresh)break;++available;}
  // Cached tails cannot acquire more cached work within this epoch: flush them.
  bool arrivals=producer_busy||!publish.empty()||credits||hbm.resident_bursts();
  if(!(fresh&&available<goal&&arrivals)){
  record("batch_dispatch",ready.front().q,ready.front().epoch,0,goal,available);
  std::vector<Task>batch;I n=0;while(!ready.empty()&&batch.size()<tile&&ready.front().frame==fresh){batch.push_back(std::move(ready.front()));ready.pop_front();n+=batch.back().ids.size();}need(n>0,"empty score batch");U duration=cost.get(cost.s,I(fresh)*100000+I(batch.size())*128+n);gpu_busy=true;producer_busy=true;U dd=cost.get(cost.d,batch.size())*queue_scale;producerwork+=dd;dispatchwork+=dd;
  for(auto&t:batch)record("dispatch_start",t.q,t.epoch,t.page,t.request);
  e.schedule_at(Tick{e.now().value+std::max(U(1),dd)},EventPhase::Completion,[&,batch,duration]{producer_busy=false;for(auto&t:batch)record("dispatch_done",t.q,t.epoch,t.page,t.request);account();gpuactive=1;scorework+=duration;
  for(auto&t:batch){need(t.ready<=e.now().value&&q[t.q].loaded.count(t.page),"score before frame visibility");record("score_start",t.q,t.epoch,t.page,t.request,t.ids.size());}
  bool isfresh=batch.front().frame;if(isfresh){need(retire_count==0&&retired.empty(),"retirement slots still live");retire_count=batch.size();}
  for(size_t j=0;j<batch.size();j++){
   Task t=batch[j];U advance=0;if(isfresh&&early){need(lead.count({I(batch.size()),I(j)}),"missing CTA completion profile");advance=lead.at({I(batch.size()),I(j)});need(advance<duration,"CTA lead exceeds batch duration");}
   record("cta_due",t.q,t.epoch,t.page,t.request,e.now().value+duration-advance);
   e.schedule_at(Tick{e.now().value+std::max(U(1),duration-advance)},EventPhase::Completion,[&,t,isfresh]{record("cta_done",t.q,t.epoch,t.page,t.request,t.ids.size());
    if(isfresh)retired.push_back(t);else{auto&x=q[t.q];for(I v:t.ids){need(v<inv.size()&&inv[v]/3==t.page&&x.scored.insert(v).second,"wrong/duplicate cached score");++x.scores;}record("score_done",t.q,t.epoch,t.page,t.request,t.ids.size());finish_task(t.q);}schedule();});
  }
  e.schedule_at(Tick{e.now().value+std::max(U(1),duration)},EventPhase::Completion,[&,batch]{account();gpuactive=0;gpu_busy=false;record("batch_end",batch[0].q,batch[0].epoch,0,0);schedule();});schedule();});
  }
 }
 // One bounded producer service agent. Completion publication has priority.
 if(!producer_busy&&!publish.empty()){
  std::vector<Task>batch;while(!publish.empty()&&batch.size()<32){batch.push_back(std::move(publish.front()));publish.pop_front();}
  U duration=cost.get(cost.p,batch.size())*queue_scale;producer_busy=true;producerwork+=duration;publishwork+=duration;
  for(auto&t:batch)record("publish_start",t.q,t.epoch,t.page,t.request);
  e.schedule_at(Tick{e.now().value+std::max(U(1),duration)},EventPhase::Completion,[&,batch]{producer_busy=false;
   for(auto&t:batch){record("publish_done",t.q,t.epoch,t.page,t.request);Task a=t;a.ready=e.now().value;record("frame_ready",a.q,a.epoch,a.page,a.request,a.ids.size());if(split){need(inframes>0,"early frame underflow");--inframes;need(frame_owner.at(a.slot)==a.request,"split frame owner");frame_owner.erase(a.slot);frame_free.insert(a.slot);record("frame_release",a.q,a.epoch,a.page,a.request,1);}ready.push_back(std::move(a));}schedule();});
 }
 if(!producer_busy&&(overlap||!gpu_busy)){
  std::vector<Task>batch;
  for(size_t j=0;j<q.size();j++){auto&x=q[j];while(x.active&&!x.todo.empty()&&inframes<U(frames)&&credits<U(frames)&&(!split||leases<readycap)&&batch.size()<32){
   Task t=x.todo.front();x.todo.pop_front();t.request=id++;need(t.epoch==x.ep&&!x.loaded.count(t.page),"fresh reservation");need(!frame_free.empty(),"no physical frame slot");t.slot=*frame_free.begin();frame_free.erase(t.slot);need(frame_owner.emplace(t.slot,t.request).second,"frame overwritten");++inframes;++credits;++leases;peakframes=std::max(peakframes,inframes);peakcredits=std::max(peakcredits,credits);peakleases=std::max(peakleases,leases);record("reserve_start",j,x.ep,t.page,t.request,t.slot);batch.push_back(std::move(t));}}
  if(!batch.empty()){
   U duration=cost.get(cost.r,batch.size())*queue_scale;producer_busy=true;producerwork+=duration;reservework+=duration;
   e.schedule_at(Tick{e.now().value+std::max(U(1),duration)},EventPhase::Completion,[&,batch]{producer_busy=false;
    for(auto t:batch){t.issue=e.now().value;GlobalRequest req{GlobalRequestId{t.request},Op::Read,GlobalByteAddress{U(t.page)*4096},4096};req.expected_content=1;req.not_before=Tick{e.now().value+1};req.offered_at=e.now();auto a=h.try_submit(req);need(a.disposition==InputDisposition::Registered,"bounded HBF admission rejected");pending[t.request]=t;++q[t.q].reads;account();++readactive;record("reserve_done",t.q,t.epoch,t.page,t.request);record("issue",t.q,t.epoch,t.page,t.request);}schedule();});
  }
 }

 // Completion observation is serialized with reserve/publish/dispatch on the same producer.
 // Empty polls are charged too. Snapshot at scan start; arrivals during scan wait for next scan.
 if(!producer_busy&&retire_count){
  std::vector<Task>seen;while(!retired.empty()){seen.push_back(retired.front());retired.pop_front();}
  U pid=++poll_id,duration=cost.get(cost.o,1)*queue_scale;need(duration>0,"zero poll cost");producer_busy=true;observework+=duration;producerwork+=duration;++polls;
  record("poll_start",0,q[0].ep,0,pid,seen.size());
  e.schedule_at(Tick{e.now().value+duration},EventPhase::Completion,[&,seen,pid]{producer_busy=false;record("poll_done",0,q[0].ep,0,pid,seen.size());
   for(auto&t:seen){record("observe_done",t.q,t.epoch,t.page,t.request);auto&x=q[t.q];for(I v:t.ids){need(v<inv.size()&&inv[v]/3==t.page&&x.scored.insert(v).second,"wrong/duplicate score");++x.scores;}record("score_done",t.q,t.epoch,t.page,t.request,t.ids.size());need(leases>0&&retire_count>0,"retirement underflow");--leases;--retire_count;record("lease_release",t.q,t.epoch,t.page,t.request);
    if(!split){need(inframes>0&&frame_owner.at(t.slot)==t.request,"coupled frame owner");--inframes;frame_owner.erase(t.slot);frame_free.insert(t.slot);record("frame_release",t.q,t.epoch,t.page,t.request);}finish_task(t.q);
   }schedule();});
 }
 if(gpu_busy||retire_count||(!overlap&&(credits||hbm.resident_bursts())))return;
 if(!merge.empty()){
  int qi=merge.front();merge.pop_front();auto&x=q[qi];auto&w=x.t.w[x.ep];for(I v:w.nav)need(x.scored.count(v)&&!x.admitted.count(v),"navigation distance not ready or duplicate");I merge_n=w.nav.size()+x.t.L;I padded=1;while(padded<merge_n)padded*=2;U duration=cost.get(cost.m,padded);gpu_busy=true;account();gpuactive=1;mergework+=duration;record("merge_start",qi,x.ep,0,0,w.nav.size());
  e.schedule_at(Tick{e.now().value+std::max(U(1),duration)},EventPhase::Completion,[&,qi]{account();gpuactive=0;gpu_busy=false;auto&x=q[qi];record("merge_done",qi,x.ep,0,0);for(I v:x.t.w[x.ep].nav){need(x.admitted.insert(v).second,"duplicate navigation admission");record("nav_admit",qi,x.ep,inv[v]/3,v);}x.merging=false;++x.ep;start_epoch(qi);schedule();});return;
 }
 if(!ctrl.empty()){
  int qi=ctrl.front();ctrl.pop_front();auto&x=q[qi];auto&w=x.t.w[x.ep];I edges=w.parents.size()*x.t.degree;U duration=cost.get(cost.c,std::max(I(1),edges));gpu_busy=true;account();gpuactive=1;controlwork+=duration;record("control_start",qi,x.ep,0,0,edges);
  e.schedule_at(Tick{e.now().value+std::max(U(1),duration)},EventPhase::Completion,[&,qi]{account();gpuactive=0;gpu_busy=false;auto&x=q[qi];auto&w=x.t.w[x.ep];x.control=false;record("control_done",qi,x.ep,0,0);std::map<I,std::vector<I>>groups;for(I v:w.ids){need(v<inv.size()&&!x.scored.count(v),"invalid score dependency");groups[inv[v]/3].push_back(v);}std::set<I>fresh(w.fresh.begin(),w.fresh.end());need(fresh.size()==w.fresh.size(),"duplicate fresh page");x.remaining=groups.size();
   for(auto&[p,ids]:groups){Task t{qi,I(x.ep),p,ids,bool(fresh.count(p))};if(t.frame){need(!x.loaded.count(p),"fresh already cached");x.todo.push_back(std::move(t));fresh.erase(p);}else{need(x.loaded.count(p),"cached scoring before prior read");t.ready=e.now().value;ready.push_back(std::move(t));}}
   need(fresh.empty(),"fresh page without scored payload");if(!x.remaining){x.merging=true;merge.push_back(qi);}schedule();});return;
 }
 };
 h.start_incremental();admit();U steps=0;while(e.run_next()){if(++steps%1000000==0)std::cerr<<"PROGRESS events="<<steps<<" time_ps="<<e.now().value<<" read_frames="<<credits<<"\n";}account();need(nextq==q.size()&&!gpu_busy&&!producer_busy&&publish.empty()&&!retire_count&&retired.empty()&&frame_owner.empty()&&frame_free.size()==U(frames)&&!inframes&&!leases&&!credits&&pending.empty()&&ready.empty()&&ctrl.empty()&&merge.empty()&&hbm.resident_bursts()==0&&media.empty(),"undrained replay");need(h.workload_success()&&h.activity().drained()&&d.activity().drained(),"EventLab incomplete");
 out<<std::setprecision(15);for(size_t i=0;i<q.size();i++){auto&x=q[i];need(x.finished,"unfinished query");out<<"{\"q\":"<<i<<",\"arrival_ps\":"<<x.arrival<<",\"admit_ps\":"<<x.admit<<",\"finish_ps\":"<<x.finish<<",\"response_ps\":"<<x.finish-x.arrival<<",\"service_ps\":"<<x.finish-x.admit<<",\"pages\":"<<x.reads<<",\"scores\":"<<x.scores<<",\"cache_bytes\":"<<x.peak_cache<<"}\n";}
 out<<"{\"summary\":true,\"queries\":"<<q.size()<<",\"makespan_ps\":"<<e.now().value<<",\"HBF_outstanding_union_ps\":"<<readtime<<",\"GPU_busy_union_ps\":"<<gputime<<",\"overlap_ps\":"<<both<<",\"score_service_ps\":"<<scorework<<",\"merge_service_ps\":"<<mergework<<",\"control_service_ps\":"<<controlwork<<",\"media_summed_service_ps\":"<<mediawork<<",\"HBM_summed_burst_ps\":"<<hbmbusy<<",\"HBM_write_bytes\":"<<hbmbytes<<",\"peak_frames\":"<<peakframes<<",\"peak_read_credits\":"<<peakcredits<<",\"peak_ready_leases\":"<<peakleases<<",\"producer_service_ps\":"<<producerwork<<",\"reserve_service_ps\":"<<reservework<<",\"publish_service_ps\":"<<publishwork<<",\"dispatch_service_ps\":"<<dispatchwork<<",\"observe_service_ps\":"<<observework<<",\"polls\":"<<polls<<",\"reserved_HBM_bytes\":"<<reserved<<",\"physical_HBF_calibrated\":false,\"GPU_cost_model_calibrated\":false,\"wall_seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-wall).count()<<"}\n";
out.flush();if(logging)log.flush();
}catch(const std::exception&x){std::cerr<<"FAIL "<<x.what()<<"\n";return 1;}}
