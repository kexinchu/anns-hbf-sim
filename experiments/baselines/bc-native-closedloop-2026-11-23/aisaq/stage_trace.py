"""Optional per-query stage timeline; BC_TRACE_STAGES=1 only in profile runs."""
from pathlib import Path
import sys
r=Path(sys.argv[1])
def edit(name,old,new,count=1):
 p=r/name;s=p.read_text();assert s.count(old)==count,(name,old[:70],s.count(old),count)
 p.write_text(s.replace(old,new))
edit('include/percentile_stats.h','#pragma once','#pragma once\n#include <vector>\n#include <chrono>\n#include <cstdlib>')
edit('include/percentile_stats.h','struct QueryStats','struct BCStageEvent { uint64_t ns, kind, requests, bytes; };\nstruct QueryStats')
edit('include/percentile_stats.h','    uint64_t bc_pq_ios = 0, bc_graph_ios = 0;','    uint64_t bc_pq_ios = 0, bc_graph_ios = 0;\n    std::vector<BCStageEvent> bc_events;')
edit('include/percentile_stats.h','template <typename T>\ninline T get_percentile_stats',
'''inline bool bc_stage_enabled() {
    static const bool enabled = std::getenv("BC_TRACE_STAGES") != nullptr;
    return enabled;
}
inline void bc_stage(QueryStats *s, uint64_t kind, uint64_t count=0, uint64_t bytes=0) {
    if (!s || !bc_stage_enabled()) return;
    auto now=std::chrono::steady_clock::now().time_since_epoch();
    s->bc_events.push_back({uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()),kind,count,bytes});
}
template<class Requests> inline void bc_stage_io(QueryStats *s,uint64_t kind,const Requests &requests) {
    if (!s || !bc_stage_enabled()) return;
    uint64_t bytes=0;
    for (const auto &request:requests) bytes+=request.len;
    bc_stage(s,kind,requests.size(),bytes);
}
template <typename T>
inline T get_percentile_stats''')
for req in ['frontier_read_reqs','vec_read_reqs']:
 old=f'reader->read({req}, ctx); // synchronous IO linux'
 edit('src/pq_flash_index.cpp',old,f'bc_stage_io(stats, 1, {req});\n            '+old+f'\n            bc_stage_io(stats, 2, {req});',2)
edit('src/pq_flash_index.cpp','''        /* submit */
        if (_aisaq_pq_vectors_reader->read_pq_vectors_submit''','''        /* submit */
        bc_stage(stats, 3, n_ids, 0);
        if (_aisaq_pq_vectors_reader->read_pq_vectors_submit''')
edit('src/pq_flash_index.cpp','''        uint32_t read_vec[n_ids];       /* index array */''','''        bc_stage(stats, 4, io_count, bc_last_pq_read_bytes);
        uint32_t read_vec[n_ids];       /* index array */''')
edit('src/pq_flash_index.cpp','''        } while (read_remain > 0);
        if (stats != nullptr) {''','''        } while (read_remain > 0);
        bc_stage(stats, 5, io_count, bc_last_pq_read_bytes);
        if (stats != nullptr) {''')
edit('apps/search_disk_index.cpp','''        for (int64_t i = 0; i < (int64_t)query_num; i++)
        {
            if (!filtered_search)''','''        for (int64_t i = 0; i < (int64_t)query_num; i++)
        {
            diskann::bc_stage(stats+i, 0);
            if (!filtered_search)''')
edit('apps/search_disk_index.cpp','''        }
        auto e = std::chrono::high_resolution_clock::now();''','''            diskann::bc_stage(stats+i, 6);
        }
        auto e = std::chrono::high_resolution_clock::now();''')
edit('apps/search_disk_index.cpp','        delete[] stats;',
'''        if (diskann::bc_stage_enabled()) {
            std::ofstream trace(result_output_prefix + "_" + std::to_string(L) + "_stages.csv");
            trace << "query_row,sequence,steady_ns,kind,requests,bytes\\n";
            for (uint64_t qi=0;qi<query_num;++qi) {
                uint64_t sequence=0;
                for (const auto &event:stats[qi].bc_events)
                    trace << qi << ',' << sequence++ << ',' << event.ns << ',' << event.kind << ',' << event.requests << ',' << event.bytes << '\\n';
            }
        }
        delete[] stats;''')
print('optional stage timeline installed')
