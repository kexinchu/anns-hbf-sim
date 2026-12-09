#include "interface.hpp"
#include "../bc_gate.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>

namespace gustann {
namespace {
uint64_t ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
uint64_t envu(const char* n,uint64_t def){const char* s=getenv(n);return s?std::stoull(s):def;}
struct Read {uint64_t seq,parent;int query,node;};
struct NavStats {uint64_t active=0,external=0,adj_hits=0,page_hits=0,full_hits=0,miss_waves=0,host_waves=0;};
std::map<int,NavStats> nav_stats;
struct GpuEventStats {double ms=0;uint64_t count=0;};
std::map<int,std::map<std::string,GpuEventStats>> gpu_events;
struct Context {int start=0,count=0;uint64_t visible_after=0;bool outstanding=false,raw_miss=false;std::vector<uint64_t> parents;std::vector<Read> reads;};
std::mutex mu;std::map<int,Context> contexts;std::ofstream trace;bool tracing=false;int repetition=-99;
const uint8_t* raw_dense=nullptr;
const uint8_t* raw_index=nullptr;const uint32_t* raw_overlay=nullptr;uint64_t raw_delay=0,deferred_reads=0,deferred_bytes=0;
std::vector<int32_t> cache_mapping; uint64_t cache_count=0,cache_hits=0;
uint64_t prefault_ns=0,prefault_bytes=0,prefault_minor=0,prefault_major=0;int prefault_fallbacks=0;volatile uint8_t prefault_sink=0;
void prefault_mapping(const void*p,size_t n){if(!p||!n)return;prefault_bytes+=n;
#ifdef MADV_POPULATE_READ
 if(madvise(const_cast<void*>(p),n,MADV_POPULATE_READ)==0)return;
#endif
 prefault_fallbacks++;auto*b=(const volatile uint8_t*)p;for(size_t off=0;off<n;off+=4096)prefault_sink^=b[off];prefault_sink^=b[n-1];}
uint64_t serial=0,pinned_buffers=0,pinned_peak=0,device_peak=0,algorithm_device_peak=0;
void emit(int cid,const Read&r,const char*kind,uint64_t timestamp){if(tracing)trace<<repetition<<','<<cid<<','<<r.query<<','<<r.seq<<','<<r.parent<<','<<r.node<<','<<kind<<','<<timestamp<<'\n';}
void emit_context(int cid,const char*kind,uint64_t timestamp){auto it=contexts.find(cid);if(it!=contexts.end())for(auto&r:it->second.reads)emit(cid,r,kind,timestamp);}
}
bool bc_raw_packed(){return raw_dense!=nullptr;}
const int32_t* bc_cache_mapping_host(){return cache_mapping.empty()?nullptr:cache_mapping.data();}
uint64_t bc_cache_count(){return cache_count;}
void bc_phase(int cid,int query,int count,const char*event){if(const char*path=getenv("BC_PHASE_TRACE")){std::lock_guard<std::mutex>l(mu);std::ofstream f(path,std::ios::app);f<<repetition<<','<<cid<<','<<query<<','<<count<<','<<event<<','<<ns()<<'\n';}}
void bc_nav_round(int cid,int query_base,int count,int round,const int32_t*request){
 std::lock_guard<std::mutex>l(mu);auto&z=nav_stats[repetition];uint64_t active=0,miss=0,adj=0,page=0,full=0;
 const auto*am=bc_adjacency_cache_mapping_host();
 for(int q=0;q<count;q++){int node=request[q];if(node<0)continue;active++;
  if(bc_split_adjacency())full++;
  else if(am&&am[node]>=0)adj++;
  else if(!raw_dense&&!cache_mapping.empty()&&cache_mapping[node]>=0)page++;
  else miss++;
 }
 z.active+=active;z.external+=miss;z.adj_hits+=adj;z.page_hits+=page;z.full_hits+=full;z.host_waves+=(active>0);z.miss_waves+=(miss>0);
 if(const char*path=getenv("BC_NAV_WAVE_TRACE")){std::ofstream f(path,std::ios::app);f<<repetition<<','<<cid<<','<<query_base<<','<<count<<','<<round<<','<<active<<','<<miss<<','<<adj<<','<<page<<','<<full<<'\n';}
}
void bc_gpu_event(int cid,const char*stage,float ms){std::lock_guard<std::mutex>l(mu);auto&z=gpu_events[repetition][stage];z.ms+=ms;z.count++;}
void bc_gate_begin_run(int rep){std::lock_guard<std::mutex>l(mu);repetition=rep;}
void bc_gate_query_start(int cid,int start,int count){std::lock_guard<std::mutex>l(mu);auto&c=contexts[cid];if(c.outstanding)throw std::runtime_error("new query while prior pages withheld");c.start=start;c.count=count;c.parents.assign(count,0);c.reads.clear();}
void bc_gate_observe(int cid,const char*event){std::lock_guard<std::mutex>l(mu);emit_context(cid,event,ns());}
void bc_gate_memory(uint64_t used,uint64_t algorithm,uint64_t pinned){std::lock_guard<std::mutex>l(mu);device_peak=std::max(device_peak,used);algorithm_device_peak=std::max(algorithm_device_peak,algorithm);pinned_peak=std::max(pinned_peak,pinned+pinned_buffers);if(algorithm>envu("BC_DEVICE_BUDGET_BYTES",envu("BC_DEVICE_BUDGET",8ULL<<30))||pinned+pinned_buffers>envu("BC_PINNED_BUDGET",1ULL<<30))throw std::runtime_error("declared device or pinned budget exceeded");}

void bc_raw_batch_begin(int cid){std::lock_guard<std::mutex>l(mu);contexts[cid].reads.clear();contexts[cid].raw_miss=false;}
void bc_raw_copy(int cid,int query,int node,void*dst){
 Read r;
 {std::lock_guard<std::mutex>l(mu);r={++serial,0,query,node};if(tracing)contexts[cid].reads.push_back(r);emit(cid,r,"request_ready_enqueue",ns());if(!cache_mapping.empty()&&cache_mapping[node]>=0){cache_hits++;emit(cid,r,"gpu_cache_hit",ns());return;}contexts[cid].raw_miss=true;emit(cid,r,"host_copy_begin",ns());}
 // Each context owns its staging slice; copying must not hold the global trace/counter lock.
 memcpy(dst,raw_dense?raw_dense+8+uint64_t(node/2)*PAGE_SIZE:raw_index+uint64_t(node+1)*PAGE_SIZE,PAGE_SIZE);
 {std::lock_guard<std::mutex>l(mu);emit(cid,r,"host_copy_done",ns());deferred_reads++;deferred_bytes+=PAGE_SIZE;}
}
void bc_raw_visibility(int cid){uint64_t target;{std::lock_guard<std::mutex>l(mu);target=ns()+(contexts[cid].raw_miss?raw_delay:0);}while(ns()<target){} std::lock_guard<std::mutex>l(mu);emit_context(cid,"host_visibility_granted",ns());}
void bc_dump_expanded(int cid,int query,const int*ids,int count){if(const char*path=getenv("BC_EXPANDED_OUT")){std::lock_guard<std::mutex>l(mu);std::ofstream f(path,std::ios::binary|std::ios::app);int header[]={repetition,cid,query,count};f.write((char*)header,sizeof(header));f.write((char*)ids,count*4);}}

// Controlled host-memory endpoint. Delay begins AFTER actual host page copies.
// No bandwidth scaling, NAND model, hidden on-device backing store or HBF claim.
class MemLoaderGate:public IndexLoader {
 int fd=-1,overlay_fd=-1,raw_fd=-1;size_t raw_dense_bytes=0;uint8_t*index=nullptr;const uint32_t*overlay=nullptr;size_t mapped_bytes=0,overlay_bytes=0;int64_t pages=0;
 uint64_t delay_ns=0,submitted=0,bytes=0;std::map<uint8_t*,uint64_t> buffers;
 public:
 MemLoaderGate(const char*filename,int64_t num_pages):pages(num_pages){
  fd=open(filename,O_RDONLY);if(fd<0)throw std::runtime_error("open index");struct stat st;if(fstat(fd,&st))throw std::runtime_error("stat index");mapped_bytes=st.st_size;
  if(mapped_bytes!=size_t(num_pages+1)*PAGE_SIZE)throw std::runtime_error("index size/header mismatch");
  index=(uint8_t*)mmap(nullptr,mapped_bytes,PROT_READ,MAP_SHARED,fd,0);if(index==MAP_FAILED)throw std::runtime_error("mmap index");
  delay_ns=envu("BC_FEEDBACK_US",0)*1000;raw_index=index;raw_delay=delay_ns;
  if(const char*rp=getenv("BC_RAW_FBIN")){if(!bc_deferred_refine())throw std::runtime_error("packedraw requires deferred raw refinement");raw_fd=open(rp,O_RDONLY);if(raw_fd<0||fstat(raw_fd,&st))throw std::runtime_error("raw fbin open");raw_dense_bytes=st.st_size;if(raw_dense_bytes!=uint64_t(pages)*2048+8)throw std::runtime_error("raw fbin size");raw_dense=(uint8_t*)mmap(nullptr,raw_dense_bytes,PROT_READ,MAP_SHARED,raw_fd,0);if(raw_dense==MAP_FAILED)throw std::runtime_error("raw fbin mmap");}
  if(const char*cp=getenv("BC_CACHE_IDS")){std::ifstream f(cp,std::ios::binary);if(!f)throw std::runtime_error("cache ids open");cache_mapping.assign(pages,-1);uint32_t id;uint64_t cap=envu("BC_CACHE_PAGES",1000000);while(cache_count<cap&&f.read((char*)&id,4)){if(id>=pages)throw std::runtime_error("cache ids invalid");if(cache_mapping[id]>=0)continue;if(raw_dense){uint32_t first=id&~1u;cache_mapping[first]=cache_count;if(first+1<pages)cache_mapping[first+1]=cache_count;}else cache_mapping[id]=cache_count;cache_count++;}}
  if(const char*path=getenv("BC_EDGE_OVERLAY")){overlay_fd=open(path,O_RDONLY);if(overlay_fd<0||fstat(overlay_fd,&st))throw std::runtime_error("open overlay");overlay_bytes=st.st_size;if(overlay_bytes!=size_t(pages)*65*4)throw std::runtime_error("overlay size");overlay=(uint32_t*)mmap(nullptr,overlay_bytes,PROT_READ,MAP_SHARED,overlay_fd,0);if(overlay==MAP_FAILED)throw std::runtime_error("mmap overlay");}
  if(getenv("BC_PREFAULT_HOST")){rusage before{},after{};getrusage(RUSAGE_SELF,&before);auto begin=ns();prefault_mapping(index,mapped_bytes);prefault_mapping(raw_dense,raw_dense_bytes);prefault_mapping(overlay,overlay_bytes);prefault_ns=ns()-begin;getrusage(RUSAGE_SELF,&after);prefault_minor=after.ru_minflt-before.ru_minflt;prefault_major=after.ru_majflt-before.ru_majflt;}
  std::lock_guard<std::mutex>l(mu);contexts.clear();nav_stats.clear();gpu_events.clear();serial=0;device_peak=algorithm_device_peak=pinned_peak=0;
  if(const char*path=getenv("BC_GATE_TRACE")){trace.open(path,std::ios::out|std::ios::trunc);if(!trace)throw std::runtime_error("trace open");tracing=true;trace<<"rep,context,query,request,parent_request,node,event,monotonic_ns\n";}
 }
 void submit_task(const std::vector<IoRequest>& requests,int,int cid)override{
  std::lock_guard<std::mutex>l(mu);auto&c=contexts[cid];if(c.outstanding)throw std::runtime_error("overwrite withheld page");c.reads.clear();
  uint64_t enqueue=ns(); bool any_miss=false;
  for(auto[blk,dst]:requests){
   if(blk<0||blk>=pages)throw std::runtime_error("page out of bounds");
   // buffer slice identifies the query position, including gaps from finished queries.
   int qslot=-1;
   for(auto&b:buffers){auto ptr=reinterpret_cast<uintptr_t>(dst);auto base=reinterpret_cast<uintptr_t>(b.first);if(ptr>=base&&ptr<base+b.second){auto off=ptr-base;if(off%PAGE_SIZE)throw std::runtime_error("unaligned page destination");qslot=off/PAGE_SIZE;break;}}
   if(qslot<0||qslot>=c.count)throw std::runtime_error("query/buffer mismatch");
   Read r{++serial,c.parents[qslot],c.start+qslot,blk};c.parents[qslot]=r.seq;c.reads.push_back(r);emit(cid,r,"request_ready_enqueue",enqueue);
   const auto*adjmap=bc_adjacency_cache_mapping_host();
   if(adjmap&&adjmap[blk]>=0){emit(cid,r,"gpu_adjacency_cache_hit",ns());continue;}
   // A packed raw-vector page has no adjacency and is never a navigation hit.
   if(!raw_dense&&!cache_mapping.empty()&&cache_mapping[blk]>=0){cache_hits++;emit(cid,r,"gpu_cache_hit",ns());continue;}
   any_miss=true; emit(cid,r,"host_copy_begin",ns());memcpy(dst,index+size_t(blk+1)*PAGE_SIZE,PAGE_SIZE);
   if(overlay){const uint32_t*row=overlay+size_t(blk)*65;if(row[0]>64)throw std::runtime_error("overlay degree");memcpy((uint8_t*)dst+2048,row,65*4);}
   emit(cid,r,"host_copy_done",ns());submitted++;bytes+=PAGE_SIZE;
  }
  c.visible_after=ns()+(any_miss?delay_ns:0);c.outstanding=!requests.empty();
 }
 bool poll_task(int cid)override{
  std::lock_guard<std::mutex>l(mu);auto&c=contexts[cid];if(!c.outstanding)return true;
  auto now=ns();if(now<c.visible_after)return false;
  emit_context(cid,"host_visibility_granted",now);c.outstanding=false;return true;
 }
 uint8_t*create_buffer(int64_t size)override{auto*p=new uint8_t[size];std::lock_guard<std::mutex>l(mu);buffers[p]=size;pinned_buffers+=size;pinned_peak=std::max(pinned_peak,pinned_buffers);return p;}
 void destroy_buffer(uint8_t*p)override{{std::lock_guard<std::mutex>l(mu);auto i=buffers.find(p);if(i==buffers.end())throw std::runtime_error("unknown buffer");pinned_buffers-=i->second;buffers.erase(i);}delete[]p;}
 ~MemLoaderGate(){
  std::lock_guard<std::mutex>l(mu);if(tracing){trace.flush();trace.close();tracing=false;}
  if(const char*path=getenv("BC_GPU_EVENT_STATS")){
   std::ofstream f(path);f<<"{\"scope\":\"CUDA event spans; stage sums across contexts can overlap and are not GPU active-time unions\",\"repetitions\":[";bool first_rep=true;
   for(const auto&rep:gpu_events){if(!first_rep)f<<',';first_rep=false;f<<"{\"rep\":"<<rep.first<<",\"stages\":{";bool first_stage=true;
    for(const auto&item:rep.second){if(!first_stage)f<<',';first_stage=false;f<<'"'<<item.first<<"\":{\"sum_ms\":"<<item.second.ms<<",\"intervals\":"<<item.second.count<<'}';}f<<"}}";}f<<"]}\n";
  }
  if(const char*path=getenv("BC_NAV_STATS")){
   std::ofstream f(path);f<<"{\"adjacency_cache_nodes\":"<<bc_adjacency_cache_count()<<",\"adjacency_cache_gpu_bytes\":"<<bc_adjacency_cache_gpu_bytes()<<",\"adjacency_cache_host_map_bytes\":"<<bc_adjacency_cache_host_bytes()<<",\"repetitions\":[";bool first=true;
   for(const auto&item:nav_stats){const auto&z=item.second;if(!first)f<<',';first=false;f<<"{\"rep\":"<<item.first<<",\"navigation_node_requests\":"<<z.active<<",\"external_node_requests\":"<<z.external<<",\"adjacency_hits\":"<<z.adj_hits<<",\"record_page_hits\":"<<z.page_hits<<",\"full_resident_hits\":"<<z.full_hits<<",\"submitted_host_control_waves\":"<<z.host_waves<<",\"nonempty_external_waves\":"<<z.miss_waves<<'}';}f<<"]}\n";
  }
  if(const char*path=getenv("BC_GATE_SUMMARY")){std::ofstream f(path);f<<"{\"scope\":\"actual host-memory 4KiB copies and native GPU execution with optional post-copy visibility intervention; no HBF hardware or timing model\",\"requests\":"<<submitted<<",\"deferred_raw_requests\":"<<deferred_reads<<",\"deferred_raw_bytes\":"<<deferred_bytes<<",\"cache_hits\":"<<cache_hits<<",\"cache_pages\":"<<cache_count<<",\"host_cache_mapping_bytes\":"<<cache_mapping.size()*4<<",\"host_copy_bytes\":"<<bytes<<",\"feedback_delay_ns\":"<<delay_ns<<",\"backing_index_bytes\":"<<mapped_bytes<<",\"prefault_enabled\":"<<(getenv("BC_PREFAULT_HOST")?"true":"false")<<",\"prefault_ns\":"<<prefault_ns<<",\"prefault_mapping_bytes\":"<<prefault_bytes<<",\"prefault_minor_faults\":"<<prefault_minor<<",\"prefault_major_faults\":"<<prefault_major<<",\"prefault_touch_fallbacks\":"<<prefault_fallbacks<<",\"packed_raw_backing_bytes\":"<<raw_dense_bytes<<",\"edge_overlay_host_bytes\":"<<overlay_bytes<<",\"device_used_peak_bytes\":"<<device_peak<<",\"algorithm_device_peak_bytes\":"<<algorithm_device_peak<<",\"pinned_peak_bytes\":"<<pinned_peak<<"}\n";}
  if(raw_dense&&raw_dense!=MAP_FAILED)munmap((void*)raw_dense,raw_dense_bytes);if(raw_fd>=0)close(raw_fd);raw_dense=nullptr;
  if(index&&index!=MAP_FAILED)munmap(index,mapped_bytes);if(overlay&&overlay!=MAP_FAILED)munmap((void*)overlay,overlay_bytes);if(fd>=0)close(fd);if(overlay_fd>=0)close(overlay_fd);
 }
};
std::shared_ptr<IndexLoader>create_mem_loader_sync(const char*filename,int64_t num_pages){return std::make_shared<MemLoaderGate>(filename,num_pages);}
}
