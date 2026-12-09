#!/usr/bin/env python3
"""Optional, separate 32-query-only native page I/O timeline capture."""
from pathlib import Path
import sys
repo=Path(sys.argv[1])
stats=repo/'include/percentile_stats.h'
s=stats.read_text();assert 'BCPageWave' not in s
s=s.replace('  struct QueryStats {', '''  struct BCPageWave {
    uint64_t submit_begin_ns=0, submit_end_ns=0, compute_end_ns=0, wait_end_ns=0;
    std::vector<uint64_t> offsets;
  };
  struct QueryStats {
    bool bc_profile=false;
    std::vector<BCPageWave> bc_waves;''')
stats.write_text(s)
driver=repo/'tests/search_disk_index.cpp';s=driver.read_text()
s=s.replace('load_rss_bytes','load_rss_mib_floor').replace('cache_rss_bytes','cache_rss_mib_floor').replace('native_peak_rss_bytes','native_peak_rss_mib_floor')
a='  std::string warmup_query_file = index_path_prefix + "_sample_data.bin";';assert s.count(a)==1
s=s.replace(a,a+'''\n  if (const char* bc_train=std::getenv("BC_CACHE_TRAIN_FILE")) warmup_query_file=bc_train;''')
a='    auto stats = new diskann::QueryStats[query_num];';assert s.count(a)==1
s=s.replace(a,a+'''
    if (std::getenv("BC_PROFILE_IO_PREFIX")) {
      if (query_num>32) throw std::runtime_error("BC page profile is limited to 32 queries");
      for(size_t bc_i=0;bc_i<query_num;++bc_i) stats[bc_i].bc_profile=true;
    }''')
a='    delete[] stats;';assert s.count(a)==1
s=s.replace(a,r'''
    if (const char* bc_profile_prefix=std::getenv("BC_PROFILE_IO_PREFIX")) {
      std::ofstream bc_trace(std::string(bc_profile_prefix)+"_L"+std::to_string(L)+".csv");
      if(!bc_trace) throw std::runtime_error("Cannot open BC page timeline");
      bc_trace<<"query_local_id,io_wave,read_offset,read_bytes,submit_begin_ns,submit_end_ns,compute_end_ns,wait_end_ns\n";
      for(size_t bc_i=0;bc_i<query_num;++bc_i) {
        for(size_t bc_w=0;bc_w<stats[bc_i].bc_waves.size();++bc_w) {
          const auto& e=stats[bc_i].bc_waves[bc_w];
          for(auto offset:e.offsets) bc_trace<<bc_i<<','<<bc_w<<','<<offset<<",4096,"<<e.submit_begin_ns<<','<<e.submit_end_ns<<','<<e.compute_end_ns<<','<<e.wait_end_ns<<'\n';
        }
      }
    }
''' + a)
driver.write_text(s)
core=repo/'src/page_search.cpp';s=core.read_text()
if '#include <chrono>' not in s:s='#include <chrono>\n'+s
start=s.index('  void PQFlashIndex<T>::page_search(')
end=s.index('  template<typename T>',start+1)
f=s[start:end]
a='    while (k < cur_list_size && num_ios < io_limit) {';assert f.count(a)==1
f=f.replace(a,'''    auto bc_now=[](){return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();};
    const bool bc_profile=stats && stats->bc_profile;
'''+a+'''\n      BCPageWave bc_event;''')
a='        n_ops = reader->submit_reqs(frontier_read_reqs, ctx);';assert f.count(a)==1
f=f.replace(a,'''        if(bc_profile) {
          for(const auto& req:frontier_read_reqs) bc_event.offsets.push_back(req.offset);
          bc_event.submit_begin_ns=bc_now();
        }
'''+a+'''\n        if(bc_profile) bc_event.submit_end_ns=bc_now();''')
a='        reader->get_events(ctx, n_ops);';assert f.count(a)==1
f=f.replace(a,'''        if(bc_profile) bc_event.compute_end_ns=bc_now();
'''+a+'''
        if(bc_profile) {
          bc_event.wait_end_ns=bc_now();
          stats->bc_waves.push_back(std::move(bc_event));
        }''')
core.write_text(s[:start]+f+s[end:])
print('Added opt-in <=32-query page timeline, common cache-training input, and corrected native RSS units.')
