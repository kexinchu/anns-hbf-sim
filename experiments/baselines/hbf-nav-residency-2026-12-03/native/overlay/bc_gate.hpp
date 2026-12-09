#pragma once
#include <cstdint>
namespace gustann {
void bc_gate_begin_run(int rep);
void bc_gate_query_start(int cid,int start,int count);
void bc_gate_observe(int cid,const char* event);
void bc_gate_memory(uint64_t used_device_bytes,uint64_t algorithm_device_bytes,uint64_t pinned_bytes);
}
namespace gustann {
const int32_t* bc_cache_mapping_host();
uint64_t bc_cache_count();
int32_t* bc_cache_mapping_device();
uint8_t* bc_cache_pages_device();
}
namespace gustann {
const uint32_t* bc_split_adjacency();
void bc_raw_batch_begin(int cid);
void bc_raw_copy(int cid,int query,int node,void*dst);
void bc_raw_visibility(int cid);
void bc_dump_expanded(int cid,int query,const int*ids,int count);
}
namespace gustann { void bc_phase(int cid,int query_base,int count,const char*event); }
namespace gustann { bool bc_raw_packed(); }
namespace gustann { int bc_split_stride(); }

namespace gustann {
bool bc_deferred_refine();
const int32_t* bc_adjacency_cache_mapping_host();
const int32_t* bc_adjacency_cache_mapping_device();
const uint32_t* bc_adjacency_cache_rows_device();
uint64_t bc_adjacency_cache_count();
uint64_t bc_adjacency_cache_gpu_bytes();
uint64_t bc_adjacency_cache_host_bytes();
void bc_nav_round(int cid,int query_base,int count,int round,const int32_t*request);
}

namespace gustann { void bc_gpu_event(int cid,const char*stage,float milliseconds); }
