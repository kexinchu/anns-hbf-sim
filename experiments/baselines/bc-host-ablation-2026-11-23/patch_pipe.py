#!/usr/bin/env python3
"""Apply to a NEW copy of the frozen instrumented-cqe-guard source."""
import sys,shutil
from pathlib import Path
r=Path(sys.argv[1])
def edit(name,old,new,count=1):
 p=r/name;s=p.read_text();assert s.count(old)==count,(name,old[:90],s.count(old));p.write_text(s.replace(old,new))
shutil.copy2(Path(__file__).with_name('bc_host.h'),r/'include/bc_host.h')
edit('include/ssd_index_defs.h','struct IORequest {','struct IORequest {\n  bool bc_trace = false;\n  uint64_t bc_cqe_ns = 0;')
edit('include/utils/percentile_stats.h','#include "utils.h"','#include "utils.h"\n#include "bc_host.h"')
edit('include/utils/percentile_stats.h','  struct QueryStats {','''  struct QueryStats {
    uint64_t host_hits=0,host_misses=0;
    std::vector<bc_host::Read> host_reads;
    std::vector<bc_host::Event> host_events;
    void he(uint64_t kind,uint64_t id=0,uint64_t a=0,uint64_t b=0,uint64_t c=0,uint64_t d=0) {
      if(audit_enabled) host_events.push_back({bc_ns(),kind,id,a,b,c,d});
    }''')
edit('include/utils/percentile_stats.h','      if (ins.second) audit_events.push_back','      if (ins.second) he(1,id,parent,depth);\n      if (ins.second) audit_events.push_back')
reader=r/'src/utils/linux_aligned_file_reader.cpp';s=reader.read_text();start=s.index('#elif defined(USE_URING)');end=s.index('\n#else\n#include "linux_aligned_file_reader.h"',start);part=s[start:end]
part=part.replace('#include <atomic>','#include <atomic>\n#include "bc_host.h"')
assert part.count('    bc_require_full_completion(req, cqes[i]->res);')==2
part=part.replace('    bc_require_full_completion(req, cqes[i]->res);','    bc_require_full_completion(req, cqes[i]->res);\n    if(req->bc_trace) req->bc_cqe_ns=bc_ns();')
# Guard the one-request asynchronous submission used by pipe_search.
old='''  auto sqe = io_uring_get_sqe(ring);
  req.finished = false;'''
assert part.count(old)==1
part=part.replace(old,'''  auto sqe = io_uring_get_sqe(ring);
  if(!sqe) throw std::runtime_error("BC no SQE");
  req.finished = false;''')
old='''  io_uring_submit(ring);
}

void LinuxAlignedFileReader::send_io(std::vector'''
assert part.count(old)==1
part=part.replace(old,'''  int submitted=io_uring_submit(ring);
  if(submitted!=1) throw std::runtime_error("BC async submit count");
}

void LinuxAlignedFileReader::send_io(std::vector''')
reader.write_text(s[:start]+part+s[end:])

p='src/search/pipe_search_common.h'
edit(p,'#include <limits>','#include <limits>\n#include <deque>\n#include "bc_host.h"')
edit(p,'    Timer query_timer;','    Timer query_timer;\n    if(stats) stats->he(0);')
edit(p,'      unsigned nbors_cand_size = 0;','      if(stats) stats->he(5,parent_id);\n      unsigned nbors_cand_size = 0;')
edit(p,'      n_computes += nbors_cand_size;','      n_computes += nbors_cand_size;') if False else None
edit(p,'    // --- Stats init ---','    // --- Stats init ---') if False else None
# End of neighbor scoring/publication is a distinct causal boundary.
edit(p,'\n    };\n\n    // --- Stats init ---','\n      if(stats) stats->he(6,parent_id,nbors_cand_size);\n    };\n\n    // --- Stats init ---')
edit(p,'      bool finished() {','      bool promoted=false;\n      size_t trace_index=0;\n      bool finished() {')
edit(p,'    std::queue<io_t> on_flight_ios;','    std::deque<io_t> on_flight_ios;')
edit(p,'      item.flag = false;','      uint64_t select_ns=(stats && stats->audit_enabled)?bc_ns():0;\n      item.flag = false;')
edit(p,'      reader->send_read(req, ctx);','''      req.bc_trace=stats && stats->audit_enabled;
      uint64_t sb=req.bc_trace?bc_ns():0;
      bc_host::cache.train(req.offset,req.len);
      bool hit=bc_host::cache.copy(req.offset,req.len,req.buf);
      if(hit) {req.finished=true;if(req.bc_trace)req.bc_cqe_ns=bc_ns();}
      else reader->send_read(req, ctx);
      uint64_t se=req.bc_trace?bc_ns():0;
      if(stats) {stats->host_hits+=hit;stats->host_misses+=!hit;}
      size_t ti=0;
      if(req.bc_trace) {ti=stats->host_reads.size();stats->host_reads.push_back(
        {item.id,req.offset,req.len,select_ns,sb,se,0,0,uint64_t(hit)});}''')
edit(p,'      on_flight_ios.push(io_t{item, pid, loc, &req, UINT32_MAX});','      on_flight_ios.push_back(io_t{item, pid, loc, &req, UINT32_MAX,false,ti});')
edit(p,'      unsigned n_in = 0, n_out = 0;','''      unsigned n_in = 0, n_out = 0;
      auto publish = [&](io_t &io) {
        if(io.promoted) return;
        io.promoted=true;
        id_buf_map.insert(std::make_pair(io.nbr.id,node_from_page((char*)io.read_req->buf,io.loc)));
        if(stats && stats->audit_enabled) {
          auto &hr=stats->host_reads.at(io.trace_index);
          hr.cqe_ns=io.read_req->bc_cqe_ns;hr.promote_ns=bc_ns();
        }
      };
      // Early publication only. FIFO retirement preserves the original buffer
      // reuse/window discipline; no out-of-order recycling of request slots.
      if(bc_host::cache.early_promote) for(auto &io:on_flight_ios) if(io.finished()) publish(io);''')
edit(p,'        id_buf_map.insert(std::make_pair(io.nbr.id, node_from_page((char *) io.read_req->buf, io.loc)));','        publish(io);')
edit(p,'        on_flight_ios.pop();','        on_flight_ios.pop_front();')
edit(p,'        if (compute_exact_dists_and_push(dnode, id)) {','        if(stats) stats->he(4,id);\n        if (compute_exact_dists_and_push(dnode, id)) {')
edit(p,'    while (!terminate()) {','''    uint64_t last_signature=UINT64_MAX;
    while (!terminate()) {
      if(stats && stats->audit_enabled) {
        uint64_t unread=0,pending=0;
        for(const auto &n:pool) unread+=n.flag;
        for(auto &io:on_flight_ios) pending+=!io.finished();
        uint64_t sig=unread | (pending<<16) | (on_flight_ios.size()<<32) | (id_buf_map.size()<<48);
        if(sig!=last_signature) {stats->he(7,cur_beam_width,unread,pending,on_flight_ios.size(),id_buf_map.size());last_signature=sig;}
      }''')
edit(p,'    // Drain remaining in-flight IOs.','    if(stats) stats->he(8);\n    // Drain remaining in-flight IOs.')
edit(p,'    push_query_buf(query_buf);','    if(stats) stats->he(9);\n    push_query_buf(query_buf);')

p='tests/search_disk_index.cpp'
edit(p,'  omp_set_num_threads(num_threads);','  bc_host::cache.init(index_prefix_path+"_disk.index");\n  omp_set_num_threads(num_threads);')
edit(p,'        rows << "]}\\n";','''        rows << "],\\"host_hits\\":"<<q.host_hits<<",\\"host_misses\\":"<<q.host_misses<<",\\"host_reads\\":[";
        for(size_t j=0;j<q.host_reads.size();++j) {
          if(j)rows<<",";const auto &h=q.host_reads[j];
          rows<<"["<<h.node<<","<<h.offset<<","<<h.bytes<<","<<h.select_ns<<","<<h.submit_begin_ns<<","<<h.submit_end_ns<<","<<h.cqe_ns<<","<<h.promote_ns<<","<<h.hit<<"]";
        }
        rows<<"],\\"host_events\\":[";
        for(size_t j=0;j<q.host_events.size();++j) {
          if(j)rows<<",";const auto &h=q.host_events[j];
          rows<<"["<<h.ns<<","<<h.kind<<","<<h.id<<","<<h.a<<","<<h.b<<","<<h.c<<","<<h.d<<"]";
        }
        rows << "]}\\n";''')
edit(p,'    run_tests(test_id, true);','    run_tests(test_id, true);') if False else None
edit(p,'  return 0;\n}\n\nint main','  bc_host::cache.save_training();\n  return 0;\n}\n\nint main')
print('Patched isolated PipeANN: immutable trained pages, host CQE/promotion/consume clocks, optional early publication.')
