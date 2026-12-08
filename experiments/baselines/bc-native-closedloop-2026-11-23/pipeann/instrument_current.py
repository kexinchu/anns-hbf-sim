#!/usr/bin/env python3
"""Add output/accounting to official PipeANN 9fc73d09; no scheduling change.
Detailed dependency events are opt-in, and must be run separately from timing.
"""
from pathlib import Path
import argparse
p=argparse.ArgumentParser();p.add_argument('repo',type=Path);a=p.parse_args()
def edit(name,old,new):
 f=a.repo/name;s=f.read_text();assert s.count(old)==1,(name,old[:80],s.count(old));f.write_text(s.replace(old,new))

edit('include/utils/percentile_stats.h','#include <vector>','#include <vector>\n#include <unordered_map>\n#include <limits>')
edit('include/utils/percentile_stats.h','  struct QueryStats {','''  struct AuditEvent {
    uint64_t us, offset, bytes;
    uint32_t kind, id, parent, depth;
  };
  struct QueryStats {
    bool audit_enabled = false;
    uint64_t requested_bytes = 0, request_count = 0, completed_observed = 0, completed_bytes = 0;
    uint64_t expanded_nodes = 0, max_inflight = 0;
    std::unordered_map<uint32_t,std::pair<uint32_t,uint32_t>> audit_birth;
    std::vector<AuditEvent> audit_events;
    void audit_discover(uint32_t id, uint32_t parent, uint64_t us) {
      if (!audit_enabled) return;
      uint32_t depth = 0;
      if (parent != UINT32_MAX) depth = audit_birth.at(parent).second + 1;
      auto ins = audit_birth.emplace(id,std::make_pair(parent,depth));
      if (ins.second) audit_events.push_back({us,0,0,parent==UINT32_MAX?0u:1u,id,parent,depth});
    }
    void audit_event(uint32_t kind,uint32_t id,uint64_t offset,uint64_t bytes,uint64_t us) {
      if (!audit_enabled) return;
      const auto &b=audit_birth.at(id);
      audit_events.push_back({us,offset,bytes,kind,id,b.first,b.second});
    }
''')

pipe='src/search/pipe_search_common.h'
edit(pipe,'auto compute_and_push_nbrs = [&](DiskNode<T> &node) {','auto compute_and_push_nbrs = [&](DiskNode<T> &node, unsigned parent_id) {')
edit(pipe,'    // --- Unified neighbor expansion','    // --- Unified neighbor expansion') if False else None
edit(pipe,'      n_computes += nbors_cand_size;','''      if (stats && stats->audit_enabled) {
        for (unsigned m=0;m<nbors_cand_size;++m)
          stats->audit_discover(nbr_ids[m], parent_id, query_timer.elapsed());
      }
      n_computes += nbors_cand_size;''')
edit(pipe,'        visited.insert(mem_tags[i]);','''        visited.insert(mem_tags[i]);
        if (stats) stats->audit_discover(mem_tags[i],UINT32_MAX,query_timer.elapsed());''')
edit(pipe,'      visited.insert(meta_.entry_point_id);','''      visited.insert(meta_.entry_point_id);
      if (stats) stats->audit_discover(meta_.entry_point_id,UINT32_MAX,query_timer.elapsed());''')
edit(pipe,'      reader->send_read(req, ctx);','''      if (stats) {
        ++stats->request_count; stats->requested_bytes += read_io_size;
        stats->audit_event(2,item.id,req.offset,read_io_size,query_timer.elapsed());
      }
      reader->send_read(req, ctx);''')
edit(pipe,'      on_flight_ios.push(io_t{item, pid, loc, &req, UINT32_MAX});','''      on_flight_ios.push(io_t{item, pid, loc, &req, UINT32_MAX});
      if (stats) stats->max_inflight=std::max<uint64_t>(stats->max_inflight,on_flight_ios.size());''')
edit(pipe,'        io_t &io = on_flight_ios.front();','''        io_t &io = on_flight_ios.front();
        if (stats) {
          ++stats->completed_observed; stats->completed_bytes += io.read_req->len;
          stats->audit_event(3,io.nbr.id,io.read_req->offset,io.read_req->len,query_timer.elapsed());
        }''')
edit(pipe,'        compute_and_push_nbrs(dnode);','''        if (stats) {
          ++stats->expanded_nodes;
          stats->audit_event(4,id,0,0,query_timer.elapsed());
        }
        compute_and_push_nbrs(dnode,id);''')

beam='src/search/beam_search.cpp'
edit(beam,'        visited.insert(node_ids[i]);','''        visited.insert(node_ids[i]);
        if (stats) stats->audit_discover(node_ids[i],UINT32_MAX,query_timer.elapsed());''')
edit(beam,'          stats->n_hops++;','''          stats->n_hops++;
          stats->max_inflight=std::max<uint64_t>(stats->max_inflight,frontier.size());''')
edit(beam,'            stats->n_ios++;','''            stats->n_ios++;
            ++stats->request_count; stats->requested_bytes += io_size;
            stats->audit_event(2,id,offset,io_size,query_timer.elapsed());''')
edit(beam,'        reader->read_alloc(frontier_read_reqs, ctx, page_ref_out);','''        reader->read_alloc(frontier_read_reqs, ctx, page_ref_out);
        if (stats) for (size_t ai=0;ai<frontier.size();++ai) {
          const auto &req=frontier_read_reqs[ai];
          ++stats->completed_observed; stats->completed_bytes+=req.len;
          stats->audit_event(3,frontier[ai],req.offset,req.len,query_timer.elapsed());
        }''')
edit(beam,'        DiskNode<T> node = node_from_page(sector_buf, loc);','''        DiskNode<T> node = node_from_page(sector_buf, loc);
        if (stats) {
          ++stats->expanded_nodes;
          stats->audit_event(4,id,0,0,query_timer.elapsed());
        }''')
edit(beam,'          visited.insert(id);','''          visited.insert(id);
          if (stats) stats->audit_discover(id,std::get<0>(frontier_nhood),query_timer.elapsed());''')

test='tests/search_disk_index.cpp'
edit(test,'#include <limits>','#include <limits>\n#include <fstream>\n#include <cstdlib>\n#include <sys/resource.h>')
edit(test,'  idx_params.max_nthreads = std::max<uint32_t>(16, 2 * num_threads);','''  idx_params.max_nthreads = std::max<uint32_t>(16, 2 * num_threads);
  if (const char *n = std::getenv("PIPEANN_SCRATCH_THREADS")) {
    idx_params.max_nthreads = std::stoul(n);
    if (idx_params.max_nthreads < num_threads) throw std::runtime_error("insufficient scratch threads");
  }''')
edit(test,'    uint64_t L = Lvec[test_id];','''    uint64_t L = Lvec[test_id];
    unsigned trace_limit=0;
    if (const char *n=std::getenv("PIPEANN_TRACE_LIMIT")) trace_limit=std::stoul(n);
    if (output) for (size_t i=0;i<std::min<size_t>(query_num,trace_limit);++i) stats[i].audit_enabled=true;
    std::vector<uint64_t> begin_us(query_num),end_us(query_num);
    auto audit_clock=std::chrono::steady_clock::now();''')
# Record wrapper entry/return per query for all four modes with one replacement each.
for call in ['pipe_search','page_search','beam_search']:
 old=f'        _pFlashIndex->{call}(query + (i * query_dim)'
 new=f'''        begin_us[i]=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-audit_clock).count();
        _pFlashIndex->{call}(query + (i * query_dim)'''
 edit(test,old,new)
# Calls have multiline tails; use stats+i endings unique among methods.
s=(a.repo/test).read_text()
needle='                                  stats + i);'
assert s.count(needle)==3,s.count(needle)
s=s.replace(needle,needle+'\n        end_us[i]=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-audit_clock).count();')
(a.repo/test).write_text(s)
edit(test,'    delete[] stats;','''    if (output) if (const char *prefix=std::getenv("PIPEANN_OUTPUT")) {
      const std::string base=std::string(prefix)+".L"+std::to_string(L);
      std::ofstream rows(base+".jsonl");
      rows << std::setprecision(17);
      for (size_t i=0;i<query_num;++i) {
        auto &q=stats[i];
        rows << "{\\"query_row\\":" << i << ",\\"begin_us\\":" << begin_us[i] << ",\\"end_us\\":" << end_us[i]
          << ",\\"native_us\\":" << q.total_us << ",\\"native_hops\\":" << q.n_hops
          << ",\\"native_ios\\":" << q.n_ios << ",\\"requested_bytes\\":" << q.requested_bytes
          << ",\\"request_count\\":" << q.request_count << ",\\"completed_observed\\":" << q.completed_observed
          << ",\\"completed_bytes\\":" << q.completed_bytes << ",\\"expanded_nodes\\":" << q.expanded_nodes
          << ",\\"max_inflight\\":" << q.max_inflight << ",\\"ids\\":[";
        for (size_t j=0;j<recall_at;++j) {if(j)rows<<",";rows<<query_result_tags_32[i*recall_at+j];}
        rows << "],\\"distances\\":[";
        for (size_t j=0;j<recall_at;++j) {if(j)rows<<",";rows<<query_result_dists[test_id][i*recall_at+j];}
        rows << "],\\"events\\":[";
        for(size_t j=0;j<q.audit_events.size();++j) {
          if(j)rows<<",";const auto &ev=q.audit_events[j];
          rows<<"["<<ev.us<<","<<ev.kind<<","<<ev.id<<","<<ev.parent<<","<<ev.depth<<","<<ev.offset<<","<<ev.bytes<<"]";
        }
        rows << "]}\\n";
      }
      struct rusage ru;getrusage(RUSAGE_SELF,&ru);
      std::ofstream meta(base+".meta.json");
      meta<<std::setprecision(17)<<"{\\"queries\\":"<<query_num<<",\\"batch_search_seconds\\":"<<diff.count()
          <<",\\"threads\\":"<<num_threads<<",\\"scratch_threads\\":"<<idx_params.max_nthreads
          <<",\\"maxrss_kib\\":"<<ru.ru_maxrss<<",\\"trace_limit\\":"<<trace_limit
          <<",\\"mode\\":"<<search_mode<<",\\"L\\":"<<L<<",\\"width\\":"<<beamwidth<<",\\"mem_L\\":"<<mem_L<<"}\\n";
    }
    delete[] stats;''')
print('Applied output and opt-in causal-event instrumentation.')
