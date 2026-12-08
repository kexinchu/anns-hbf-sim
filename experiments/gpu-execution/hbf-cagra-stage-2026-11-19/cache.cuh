#include <cuda/atomic>
constexpr size_t CACHE_ENTRIES=65536;
__device__ unsigned long long cache_hits=0,cache_mismatches=0;
__device__ __forceinline__ size_t score_slot(uint32_t id){return (id*2654435761u)&(CACHE_ENTRIES-1);}
__device__ __forceinline__ unsigned long long score_lookup(void*base,uint32_t id,bool lead,uint32_t bits){
 unsigned long long packed=0;
 if(lead&&id!=0xffffffffu){auto p=(unsigned long long*)base+(size_t)blockIdx.y*CACHE_ENTRIES+score_slot(id);cuda::atomic_ref<unsigned long long,cuda::thread_scope_device> a(*p);packed=a.load(cuda::memory_order_relaxed);}
 int src=(threadIdx.x&31)&~((1u<<bits)-1u);uint32_t lo=__shfl_sync(0xffffffff,(uint32_t)packed,src),hi=__shfl_sync(0xffffffff,(uint32_t)(packed>>32),src);return ((unsigned long long)hi<<32)|lo;
}
__device__ __forceinline__ void score_publish(void*base,uint32_t id,float score){auto p=(unsigned long long*)base+(size_t)blockIdx.y*CACHE_ENTRIES+score_slot(id);cuda::atomic_ref<unsigned long long,cuda::thread_scope_device> a(*p);a.store(((unsigned long long)(id+1)<<32)|__float_as_uint(score),cuda::memory_order_relaxed);}
