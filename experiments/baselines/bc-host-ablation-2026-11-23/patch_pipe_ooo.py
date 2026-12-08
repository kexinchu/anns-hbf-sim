#!/usr/bin/env python3
"""Extend the isolated v1 patch with explicit out-of-order buffer ownership."""
from pathlib import Path
import sys
r=Path(sys.argv[1])
def edit(name,old,new,count=1):
 p=r/name;s=p.read_text();assert s.count(old)==count,(name,old[:70],s.count(old));p.write_text(s.replace(old,new))
edit('include/bc_host.h','  bool early_promote = false;','  int early_promote = 0;')
edit('include/bc_host.h','    early_promote = std::getenv("BC_EARLY_PROMOTE") && std::string(std::getenv("BC_EARLY_PROMOTE"))=="1";',
'''    early_promote = std::getenv("BC_EARLY_PROMOTE")?std::stoi(std::getenv("BC_EARLY_PROMOTE")):0;
    if(early_promote<0 || early_promote>2) throw std::runtime_error("unknown completion policy");''')
p='src/search/pipe_search_common.h'
edit(p,'    std::deque<io_t> on_flight_ios;','''    std::deque<io_t> on_flight_ios;
    std::vector<bool> bc_busy(MAX_N_SECTOR_READS,false);
    std::unordered_map<unsigned,uint64_t> bc_landed_slots;''')
edit(p,'      size_t trace_index=0;','      size_t trace_index=0;\n      uint64_t buffer_slot=0;')
edit(p,'      auto buf = sector_scratch + cur_buf_idx * read_io_size;','''      if(bc_host::cache.early_promote==2) {
        // A completed page stays owned until consumed or its candidate leaves
        // the bounded pool. Never recycle a slot merely because its CQE arrived.
        for(auto it=bc_landed_slots.begin();it!=bc_landed_slots.end();) {
          bool retained=false;
          for(const auto &n:pool) if(n.id==it->first && !n.visited) {retained=true;break;}
          if(!retained) {id_buf_map.erase(it->first);bc_busy[it->second]=false;it=bc_landed_slots.erase(it);}
          else ++it;
        }
        uint64_t free_slot=0;
        while(free_slot<MAX_N_SECTOR_READS && bc_busy[free_slot]) ++free_slot;
        if(free_slot==MAX_N_SECTOR_READS) throw std::runtime_error("BC bounded scratch exhausted");
        cur_buf_idx=free_slot;bc_busy[free_slot]=true;
      }
      auto buf = sector_scratch + cur_buf_idx * read_io_size;''')
edit(p,'on_flight_ios.push_back(io_t{item, pid, loc, &req, UINT32_MAX,false,ti});','on_flight_ios.push_back(io_t{item, pid, loc, &req, UINT32_MAX,false,ti,cur_buf_idx});')
edit(p,'        io.promoted=true;','''        io.promoted=true;
        if(bc_host::cache.early_promote==2) bc_landed_slots.emplace(io.nbr.id,io.buffer_slot);''')
edit(p,'      if(bc_host::cache.early_promote) for(auto &io:on_flight_ios) if(io.finished()) publish(io);',
'''      if(bc_host::cache.early_promote==1) for(auto &io:on_flight_ios) if(io.finished()) publish(io);
      if(bc_host::cache.early_promote==2) {
        for(auto it=on_flight_ios.begin();it!=on_flight_ios.end();) {
          if(!it->finished()) {++it;continue;}
          auto &io=*it;
          if(stats) {
            ++stats->completed_observed;stats->completed_bytes+=io.read_req->len;
            stats->audit_event(3,io.nbr.id,io.read_req->offset,io.read_req->len,query_timer.elapsed());
          }
          publish(io);
          if(insert_ctx!=nullptr) insert_ctx->hint_pages.push_back(io.page_id);
          io.nbr.distance<=pool.worst().distance?++n_in:++n_out;
          this->unlock_idx(idx_lock_table,io.nbr.id);
          it=on_flight_ios.erase(it);
        }
        return std::make_pair(n_in,n_out);
      }''')
edit(p,'        id_buf_map.erase(it);','''        id_buf_map.erase(it);
        if(bc_host::cache.early_promote==2) {
          auto owned=bc_landed_slots.find(id);
          if(owned==bc_landed_slots.end()) throw std::runtime_error("BC missing slot owner");
          bc_busy[owned->second]=false;bc_landed_slots.erase(owned);
        }''')
# The id reference in the original structured binding is invalid after erase.
edit(p,'        auto &[id, dnode] = *it;','        const unsigned id=it->first;\n        auto &dnode=it->second;')
# Export absolute batch origin; wrapper offsets remain microsecond-resolution.
p='tests/search_disk_index.cpp'
edit(p,'          <<",\\"threads\\":"<<num_threads',
'''          <<",\\"batch_origin_ns\\":"<<std::chrono::duration_cast<std::chrono::nanoseconds>(audit_clock.time_since_epoch()).count()
          <<",\\"threads\\":"<<num_threads''')
print('Applied explicit bounded ownership, any-completed retirement, and common clock origin.')
