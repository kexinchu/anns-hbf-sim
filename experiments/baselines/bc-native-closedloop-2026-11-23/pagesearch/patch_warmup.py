#!/usr/bin/env python3
"""Add identical optional native warmup before each timed configuration."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'tests/search_disk_index.cpp'
s=p.read_text()
assert 'BC_WARMUP_FILE' not in s
if '#include <cstdlib>' not in s:
    s=s.replace('#include <atomic>', '#include <atomic>\n#include <cstdlib>')
anchor='  bool calc_recall_flag = false;'
assert s.count(anchor)==1
s=s.replace(anchor,'''  T* bc_warmup = nullptr;
  size_t bc_warmup_num=0, bc_warmup_dim=0, bc_warmup_aligned_dim=0;
  if (const char* bc_warmup_file=std::getenv("BC_WARMUP_FILE")) {
    diskann::load_aligned_bin<T>(bc_warmup_file, bc_warmup, bc_warmup_num,
                                bc_warmup_dim, bc_warmup_aligned_dim);
    if (bc_warmup_dim != query_dim) throw std::runtime_error("BC warmup dimension mismatch");
  }
  bool calc_recall_flag = false;''')
anchor='    auto stats = new diskann::QueryStats[query_num];'
assert s.count(anchor)==1
s=s.replace(anchor,'''    // Same native search, same configuration, disjoint fixed warmup queries.
    // Warmup is excluded from the native query-loop wall timer below.
    if (bc_warmup) {
#pragma omp parallel for schedule(dynamic, 1)
      for (_s64 bc_i=0; bc_i<(int64_t)bc_warmup_num; ++bc_i) {
        std::vector<uint64_t> bc_ids(recall_at);
        std::vector<float> bc_dist(recall_at);
        const T* bc_q=bc_warmup+bc_i*bc_warmup_aligned_dim;
        if (use_page_search) {
          if (use_sq) _pFlashIndex->page_search_sq(bc_q,recall_at,mem_L,L,
            bc_ids.data(),bc_dist.data(),optimized_beamwidth,search_io_limit,
            use_reorder_data,use_ratio,nullptr);
          else _pFlashIndex->page_search(bc_q,recall_at,mem_L,L,
            bc_ids.data(),bc_dist.data(),optimized_beamwidth,search_io_limit,
            use_reorder_data,use_ratio,nullptr);
        } else _pFlashIndex->cached_beam_search(bc_q,recall_at,L,
            bc_ids.data(),bc_dist.data(),optimized_beamwidth,search_io_limit,
            use_reorder_data,nullptr,mem_L);
      }
    }
    auto stats = new diskann::QueryStats[query_num];''')
anchor='  diskann::aligned_free(query);'
assert s.count(anchor)==1
s=s.replace(anchor,anchor+'\n  if (bc_warmup) diskann::aligned_free(bc_warmup);')
p.write_text(s)
print('Added BC_WARMUP_FILE; native search semantics preserved.')
