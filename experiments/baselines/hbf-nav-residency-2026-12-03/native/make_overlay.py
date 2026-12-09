"""Source-only transformation; compilation and all execution are remote-only."""
from pathlib import Path
P=Path(__file__).resolve().parent;B=P/'base';O=P/'overlay'
def edit(name,fn):
 s=(B/name).read_text();s=fn(s);p=O/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
def one(s,old,new):
 assert s.count(old)==1,(old,s.count(old));return s.replace(old,new)
def header(s):
 return s+'''\nnamespace gustann {
bool bc_deferred_refine();
const int32_t* bc_adjacency_cache_mapping_host();
const int32_t* bc_adjacency_cache_mapping_device();
const uint32_t* bc_adjacency_cache_rows_device();
uint64_t bc_adjacency_cache_count();
uint64_t bc_adjacency_cache_gpu_bytes();
uint64_t bc_adjacency_cache_host_bytes();
void bc_nav_round(int cid,int query_base,int count,int round,const int32_t*request);
}\n'''
edit('bc_gate.hpp',header)
def hybrid(s):
 s=one(s,'#include <memory>','#include <memory>\n#include <vector>')
 s=one(s,'  int bc_split_stride(){return split_stride;}','  #include "nav_cache.inc"\n  int bc_split_stride(){return split_stride;}')
 s=one(s,'      uint64_t nc=bc_cache_count();','''      bc_init_adjacency_cache(fpath,layout_.num_pages,layout_.nodes_per_page,layout_.data_size);
      {size_t f,t;CHECK_CUDA(cudaMemGetInfo(&f,&t));uint64_t ctx=getenv("BC_CONTEXT_BYTES")?std::stoull(getenv("BC_CONTEXT_BYTES")):0;bc_gate_memory(t-f,t-f-ctx,0);}
      uint64_t nc=bc_cache_count();''')
 s=s.replace('(getenv("BC_SPLIT_ADJ") ? uint64_t(thread_cnt_)','(bc_deferred_refine() ? uint64_t(thread_cnt_)')
 s=one(s,'  HybridExecutor::~HybridExecutor() {','  HybridExecutor::~HybridExecutor() {\n    bc_free_adjacency_cache();')
 return s
edit('hybrid.cu',hybrid)
def kernel(s):
 s=one(s,'const uint32_t* resident_adj=nullptr,int resident_stride=0) {','const uint32_t* resident_adj=nullptr,int resident_stride=0,const int32_t*adj_cache_map=nullptr,const uint32_t*adj_cache_rows=nullptr) {')
 s=one(s,'    const int* buffer_u = resident_adj ? (const int*)(resident_adj+uint64_t(nodeid_u)*resident_stride) : (const int*)(buffer + bid * 4096 + edge_offset);','''    int cached_slot=adj_cache_map?adj_cache_map[nodeid_u]:-1;
    const int* buffer_u = resident_adj ? (const int*)(resident_adj+uint64_t(nodeid_u)*resident_stride) : (cached_slot>=0 ? (const int*)(adj_cache_rows+uint64_t(cached_slot)*65) : (const int*)(buffer + bid * 4096 + edge_offset));''')
 return s
edit('impl/hyd_search_v2.cuh',kernel)
def runner(s):
 s=one(s,'const int32_t* cache_map, const uint8_t* cache_data) {','const int32_t* cache_map, const uint8_t* cache_data,const int32_t*adj_cache_map) {')
 s=one(s,'    if (x == -1) return;','    if (x == -1 || (adj_cache_map && adj_cache_map[x]>=0)) return;')
 s=s.replace('if(bc_split_adjacency()&&getenv("BC_ASYNC_REFINE"))','if(bc_deferred_refine()&&getenv("BC_ASYNC_REFINE"))')
 s=s.replace('if(bc_split_adjacency())deferred_rerank();','if(bc_deferred_refine())deferred_rerank();')
 s=s.replace('if(!bc_split_adjacency()||!request_device_ready_)','if(!bc_deferred_refine()||!request_device_ready_)')
 s=one(s,'bc_cache_mapping_device(), bc_cache_pages_device());','bc_raw_packed()?nullptr:bc_cache_mapping_device(), bc_cache_pages_device(),bc_adjacency_cache_mapping_device());')
 s=s.replace('if(expanded_dev_&&!bc_split_adjacency())','if(expanded_dev_&&!bc_deferred_refine())')
 s=one(s,'bc_split_adjacency(),bc_split_stride());','bc_split_adjacency(),bc_split_stride(),bc_adjacency_cache_mapping_device(),bc_adjacency_cache_rows_device());')
 s=s.replace('bc_split_adjacency()?expanded_dev_:nullptr','bc_deferred_refine()?expanded_dev_:nullptr')
 s=one(s,'    if(!bc_split_adjacency())loader->submit_task(pages, tid, cid);','    bc_nav_round(cid,query_base_,qcnt,round,request);\n    if(!bc_split_adjacency())loader->submit_task(pages, tid, cid);')
 s=s.replace('if(bc_split_adjacency()||getenv("BC_RECORD_EXPANDED"))','if(bc_deferred_refine()||getenv("BC_RECORD_EXPANDED"))')
 s=one(s,'    if(bc_split_adjacency()){','    if(bc_deferred_refine()){')
 return s
edit('hyd_task_runner.cu',runner)
edit('hyd_task_runner.cuh',lambda s:s)
edit('driver.cpp',lambda s:s)
def mem(s):
 s=one(s,'struct Read {uint64_t seq,parent;int query,node;};','''struct Read {uint64_t seq,parent;int query,node;};
struct NavStats {uint64_t active=0,external=0,adj_hits=0,page_hits=0,full_hits=0,miss_waves=0,host_waves=0;};
std::map<int,NavStats> nav_stats;''')
 s=one(s,'void bc_gate_begin_run(int rep){','''void bc_nav_round(int cid,int query_base,int count,int round,const int32_t*request){
 std::lock_guard<std::mutex>l(mu);auto&z=nav_stats[repetition];uint64_t active=0,miss=0,adj=0,page=0,full=0;
 const auto*am=bc_adjacency_cache_mapping_host();
 for(int q=0;q<count;q++){int node=request[q];if(node<0)continue;active++;
  if(bc_split_adjacency())full++;
  else if(am&&am[node]>=0)adj++;
  else if(!raw_dense&&!cache_mapping.empty()&&cache_mapping[node]>=0)page++;
  else miss++;
 }
 z.active+=active;z.external+=miss;z.adj_hits+=adj;z.page_hits+=page;z.full_hits+=full;z.host_waves+=(active>0);z.miss_waves+=(miss>0);
 if(const char*path=getenv("BC_NAV_WAVE_TRACE")){std::ofstream f(path,std::ios::app);f<<repetition<<','<<cid<<','<<query_base<<','<<count<<','<<round<<','<<active<<','<<miss<<','<<adj<<','<<page<<','<<full<<'\\n';}
}
void bc_gate_begin_run(int rep){''')
 s=one(s,'if(!getenv("BC_SPLIT_ADJ"))throw std::runtime_error("packedraw requires split adjacency");','if(!bc_deferred_refine())throw std::runtime_error("packedraw requires deferred raw refinement");')
 s=one(s,'   if(!cache_mapping.empty()&&cache_mapping[blk]>=0){cache_hits++;emit(cid,r,"gpu_cache_hit",ns());continue;}','''   const auto*adjmap=bc_adjacency_cache_mapping_host();
   if(adjmap&&adjmap[blk]>=0){emit(cid,r,"gpu_adjacency_cache_hit",ns());continue;}
   // A packed raw-vector page has no adjacency and is never a navigation hit.
   if(!raw_dense&&!cache_mapping.empty()&&cache_mapping[blk]>=0){cache_hits++;emit(cid,r,"gpu_cache_hit",ns());continue;}''')
 s=one(s,'  std::lock_guard<std::mutex>l(mu);contexts.clear();serial=0;device_peak=algorithm_device_peak=pinned_peak=0;','  std::lock_guard<std::mutex>l(mu);contexts.clear();nav_stats.clear();serial=0;device_peak=algorithm_device_peak=pinned_peak=0;')
 s=one(s,'  if(const char*path=getenv("BC_GATE_SUMMARY")){','''  if(const char*path=getenv("BC_NAV_STATS")){
   std::ofstream f(path);f<<"{\\\"adjacency_cache_nodes\\\":"<<bc_adjacency_cache_count()<<",\\\"adjacency_cache_gpu_bytes\\\":"<<bc_adjacency_cache_gpu_bytes()<<",\\\"adjacency_cache_host_map_bytes\\\":"<<bc_adjacency_cache_host_bytes()<<",\\\"repetitions\\\":[";bool first=true;
   for(const auto&item:nav_stats){const auto&z=item.second;if(!first)f<<',';first=false;f<<"{\\\"rep\\\":"<<item.first<<",\\\"navigation_node_requests\\\":"<<z.active<<",\\\"external_node_requests\\\":"<<z.external<<",\\\"adjacency_hits\\\":"<<z.adj_hits<<",\\\"record_page_hits\\\":"<<z.page_hits<<",\\\"full_resident_hits\\\":"<<z.full_hits<<",\\\"submitted_host_control_waves\\\":"<<z.host_waves<<",\\\"nonempty_external_waves\\\":"<<z.miss_waves<<'}';}f<<"]}\\n";
  }
  if(const char*path=getenv("BC_GATE_SUMMARY")){''')
 return s
edit('io/mem_io.cpp',mem)

import runpy
runpy.run_path(str(P/"fix_frontier.py"),run_name="__main__")

runpy.run_path(str(P/"fix_unique.py"),run_name="__main__")
