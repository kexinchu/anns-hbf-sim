"""Remote-only isolated RaBitQ diagnostic patch; ordinal events, never timings."""
import socket
assert socket.gethostname().startswith(('cloudsys', 'kexin-server'))
from pathlib import Path
import sys

path=Path(sys.argv[1])/'rabitqlib/index/ivf/ivf_ssd_boundary_qd_ms_common.tpp'
s=path.read_text()
def replace(old,new,expected=1,limit=-1):
    global s
    assert s.count(old)==expected,(old[:80],s.count(old))
    s=s.replace(old,new,limit)

helper=r'''
#include <fstream>
#include <cstdint>
#include <vector>
#include <cstdlib>
namespace causal_diagnostic {
// Fixed 48-byte rows. No cycle/clock readings. Batch is a scan ordinal, NOT time.
struct Event { uint64_t kind,batch,page,id; float lower,estimate,tau,pad; };
static_assert(sizeof(Event)==48);
inline thread_local std::vector<Event> events;
inline thread_local uint64_t query_count=0, query_id=0, batch=0;
inline thread_local bool active=false;
inline const char* prefix(){static const char* p=std::getenv("RABITQ_CAUSAL_PREFIX");return p;}
inline void begin(){
    query_id=query_count++;batch=0;events.clear();
    const char* lim=std::getenv("RABITQ_CAUSAL_LIMIT");
    active=prefix() && query_id<(lim?std::strtoull(lim,nullptr,10):16);
    if(active)events.reserve(1048576);
}
inline void add(uint64_t k,uint64_t p,uint64_t id,float lo,float est,float tau){
    if(active)events.push_back({k,batch,p,id,lo,est,tau,0});
}
inline void end(){
    if(active){
        std::ofstream f(std::string(prefix())+"."+std::to_string(query_id)+".bin",std::ios::binary);
        f.write(reinterpret_cast<const char*>(events.data()),events.size()*sizeof(Event));
        if(!f)std::abort();
    }
    active=false;
}
}
'''
replace('#include <unordered_map>','#include <unordered_map>\n'+helper)
replace('        StopW total_stopw;\n\n        QueryBuffer *query_buf',
        '        causal_diagnostic::begin();\n        StopW total_stopw;\n\n        QueryBuffer *query_buf')
replace('        push_query_buf(query_buf);\n        push_ioqueue_buf(io_queue);',
        '        causal_diagnostic::end();\n        push_query_buf(query_buf);\n        push_ioqueue_buf(io_queue);')
replace('        mem_batch_binary_estdist(state.mem_data, q_obj, probe_idx,',
        '        if(causal_diagnostic::active)++causal_diagnostic::batch;\n        mem_batch_binary_estdist(state.mem_data, q_obj, probe_idx,')
replace('            if (query_buf->low_distance[idx] > distk)',
        '            causal_diagnostic::add(1,cur_page_id,state.ids[state.cur_inner_pid],\n'
        '                query_buf->low_distance[idx],query_buf->est_distance[idx],distk);\n'
        '            if (query_buf->low_distance[idx] > distk)')
replace('            slot_state_[slot_id] = kStateInflight;\n            inflight_count_++;',
        '            causal_diagnostic::add(2,query_buf->page_slots[slot_id].page_id,0,\n'
        '                query_buf->page_slots[slot_id].page_lower_bound,0,distk);\n'
        '            slot_state_[slot_id] = kStateInflight;\n            inflight_count_++;')
replace('        const char *data = io_queue->completed_data(query_buf, slot_id);',
        '        causal_diagnostic::add(3,page_cand.page_id,0,page_cand.page_lower_bound,0,knns.top_dist());\n'
        '        const char *data = io_queue->completed_data(query_buf, slot_id);')
replace('                ++boost_dists;\n\n                if (full_dist > distk)',
        '                ++boost_dists;\n                causal_diagnostic::add(4,page_cand.page_id,cand.true_data_id,\n'
        '                    cand.mem_low_dist_,full_dist,distk);\n\n                if (full_dist > distk)',expected=2,limit=1)
replace('                knns.insert(cand.true_data_id, full_dist);\n                ++knn_inserts;\n                distk = knns.top_dist();',
        '                knns.insert(cand.true_data_id, full_dist);\n                ++knn_inserts;\n                distk = knns.top_dist();\n'
        '                causal_diagnostic::add(5,page_cand.page_id,cand.true_data_id,\n'
        '                    cand.mem_low_dist_,full_dist,distk);',expected=2,limit=1)
replace('        io_queue->push_into_submit_candidate_pool(slot_id,',
        '        causal_diagnostic::add(6,page_cand.page_id,0,page_cand.page_lower_bound,0,0);\n'
        '        io_queue->push_into_submit_candidate_pool(slot_id,')
path.write_text(s)
print('patched isolated diagnostic source',path)
