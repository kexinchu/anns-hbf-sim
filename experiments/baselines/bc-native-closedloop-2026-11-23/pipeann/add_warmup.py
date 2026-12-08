#!/usr/bin/env python3
"""Same benchmark-driver warmup for pristine-core and instrumented PipeANN."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'tests/search_disk_index.cpp'
s=p.read_text()
old='  pipeann::load_bin<T>(query_bin, query, query_num, query_dim);'
new=old+'''
  T *warmup_query = nullptr;
  size_t warmup_num = 0, warmup_dim = 0;
  if (const char *warmup_file=std::getenv("BC_WARMUP_FILE")) {
    pipeann::load_bin<T>(warmup_file,warmup_query,warmup_num,warmup_dim);
    if(warmup_dim!=query_dim) throw std::runtime_error("warmup dimension mismatch");
  }
'''
assert s.count(old)==1;s=s.replace(old,new)
old='    auto s = std::chrono::high_resolution_clock::now();'
new='''    if (warmup_num) {
#pragma omp parallel for schedule(dynamic, 1)
      for (int64_t wi=0;wi<(int64_t)warmup_num;++wi) {
        std::vector<uint32_t> wid(recall_at);
        std::vector<float> wdist(recall_at);
        if(search_mode==SearchMode::PIPE_SEARCH)
          _pFlashIndex->pipe_search(warmup_query+wi*query_dim,recall_at,mem_L,L,wid.data(),wdist.data(),beamwidth,nullptr);
        else if(search_mode==SearchMode::BEAM_SEARCH)
          _pFlashIndex->beam_search(warmup_query+wi*query_dim,recall_at,mem_L,L,wid.data(),wdist.data(),beamwidth,nullptr);
        else if(search_mode==SearchMode::PAGE_SEARCH)
          _pFlashIndex->page_search(warmup_query+wi*query_dim,recall_at,mem_L,L,wid.data(),wdist.data(),beamwidth,nullptr);
        else throw std::runtime_error("warmup adapter supports pipe/beam/page only");
      }
    }
    audit_clock=std::chrono::steady_clock::now();
''' + old
assert s.count(old)==1;s=s.replace(old,new)
old='          <<",\\"mode\\":"<<search_mode'
new='''          <<",\\"warmup_queries\\":"<<warmup_num
#ifdef BC_COUNTERS
          <<",\\"core_counters_enabled\\":true"
#else
          <<",\\"core_counters_enabled\\":false"
#endif
''' + old
assert s.count(old)==1;s=s.replace(old,new)
if '--counters' in sys.argv:
 s='#define BC_COUNTERS 1\n'+s
p.write_text(s)
print('Added identical in-process configuration-matched warmup.')
