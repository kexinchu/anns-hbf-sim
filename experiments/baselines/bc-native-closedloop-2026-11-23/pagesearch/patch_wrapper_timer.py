#!/usr/bin/env python3
from pathlib import Path
import sys
p=Path(sys.argv[1])/'tests/search_disk_index.cpp';s=p.read_text()
assert 'bc_wrapper_us' not in s
a='    std::vector<uint64_t> query_result_ids_64(recall_at * query_num);';assert s.count(a)==1
s=s.replace(a,a+'\n    std::vector<double> bc_wrapper_us(query_num);')
for method in ['page_search_sq','page_search','cached_beam_search']:
    a='          _pFlashIndex->'+method+'(' if method!='cached_beam_search' else '        _pFlashIndex->'+method+'('
    assert s.count(a)==1,(method,s.count(a))
    s=s.replace(a,'          const auto bc_begin=std::chrono::steady_clock::now();\n'+a)
a='              optimized_beamwidth, search_io_limit, use_reorder_data, use_ratio, stats + i);'
assert s.count(a)==2
s=s.replace(a,a+'\n          bc_wrapper_us[i]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-bc_begin).count();')
a='            optimized_beamwidth, search_io_limit, use_reorder_data, stats + i, mem_L);';assert s.count(a)==1
s=s.replace(a,a+'\n        bc_wrapper_us[i]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-bc_begin).count();')
s=s.replace('query_local_id,total_us,n_4k', 'query_local_id,wrapper_us,total_us,n_4k')
s=s.replace("bc_csv << bc_i << ',' << bc_s.total_us", "bc_csv << bc_i << ',' << bc_wrapper_us[bc_i] << ',' << bc_s.total_us")
p.write_text(s)
print('Added actual wrapper latency around each native query invocation.')
