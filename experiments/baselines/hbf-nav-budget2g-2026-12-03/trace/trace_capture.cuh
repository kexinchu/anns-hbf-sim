#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
namespace cuvs::neighbors::cagra::detail {
// Separate trace-only ABI. Production/timing library never uses this header.
struct hbf_trace_event {uint32_t query,cta,round,type,node,reserved;};
struct hbf_trace_state {hbf_trace_event*events;unsigned long long capacity,count;unsigned int overflow,query_base;};
#ifdef __CUDACC__
__device__ __forceinline__ void hbf_trace_record(void*opaque,uint32_t query,uint32_t cta,uint32_t round,uint32_t type,uint32_t node){
 if(!opaque)return;auto*s=static_cast<hbf_trace_state*>(opaque);auto at=atomicAdd(&s->count,1ULL);
 if(at>=s->capacity){atomicExch(&s->overflow,1u);return;}
 s->events[at]={s->query_base+query,cta,round,type,node,0};
}
#endif
}
