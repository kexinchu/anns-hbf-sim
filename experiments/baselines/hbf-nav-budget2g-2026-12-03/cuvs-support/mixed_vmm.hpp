#pragma once
// Prepared integration helper. Tiny VMM capability passed; this class not runtime-validated.
#include <cuda.h>
#include <cstdint>
#include <vector>
#include <numeric>
#include <stdexcept>
#include <string>
namespace budget_vmm {
inline void check(CUresult r,const char*what){if(r!=CUDA_SUCCESS){const char*n=nullptr;cuGetErrorName(r,&n);throw std::runtime_error(std::string(what)+": "+(n?n:"unknown CUDA error"));}}
struct Ledger {size_t device_bytes=0,host_bytes=0;size_t device_limit,host_limit;};
// Caller reserves all non-VMM allocations (PQ books/workspaces/staging/selection etc.)
// by setting device_limit=2GiB - their proved maximum; alternatively use a shared allocator
// that checks this ledger at every allocation. A second independent 2GiB RMM cap is WRONG.
class Region {
 CUdeviceptr ptr_=0;size_t bytes_=0,grain_=0;Ledger*ledger_=nullptr;
 struct Chunk{CUmemGenericAllocationHandle handle=0;bool mapped=false,device=false;};
 std::vector<Chunk> chunks_;
 void clear() noexcept{
  // Caller must establish all GPU readers complete before destruction.
  for(size_t i=0;i<chunks_.size();++i){auto&c=chunks_[i];if(c.mapped)cuMemUnmap(ptr_+i*grain_,grain_);if(c.handle){cuMemRelease(c.handle);if(c.device)ledger_->device_bytes-=grain_;else ledger_->host_bytes-=grain_;}}
  if(ptr_)cuMemAddressFree(ptr_,bytes_);ptr_=0;chunks_.clear();
 }
 public:
 Region(const Region&)=delete;Region&operator=(const Region&)=delete;
 Region(CUdevice dev,int numa,size_t logical_bytes,const std::vector<bool>&device_chunks,Ledger&ledger):ledger_(&ledger){
  try{
   CUmemAllocationProp dp{},hp{};dp.type=hp.type=CU_MEM_ALLOCATION_TYPE_PINNED;dp.location={CU_MEM_LOCATION_TYPE_DEVICE,dev};hp.location={CU_MEM_LOCATION_TYPE_HOST_NUMA,numa};size_t dg=0,hg=0;
   check(cuMemGetAllocationGranularity(&dg,&dp,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"device granularity");check(cuMemGetAllocationGranularity(&hg,&hp,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"host granularity");grain_=std::lcm(dg,hg);if(!logical_bytes||logical_bytes>SIZE_MAX-(grain_-1))throw std::runtime_error("invalid region size");bytes_=(logical_bytes+grain_-1)/grain_*grain_;
   if(device_chunks.size()!=bytes_/grain_)throw std::runtime_error("placement length != actual granularity chunks");
   size_t need_device=0,need_host=0;for(bool d:device_chunks)(d?need_device:need_host)+=grain_;
   if(ledger.device_bytes>ledger.device_limit||need_device>ledger.device_limit-ledger.device_bytes||ledger.host_bytes>ledger.host_limit||need_host>ledger.host_limit-ledger.host_bytes)throw std::runtime_error("shared VMM budget exceeded");
   check(cuMemAddressReserve(&ptr_,bytes_,grain_,0,0),"reserve");chunks_.resize(device_chunks.size());
   for(size_t i=0;i<chunks_.size();++i){auto&c=chunks_[i];c.device=device_chunks[i];check(cuMemCreate(&c.handle,grain_,c.device?&dp:&hp,0),"physical create");(c.device?ledger.device_bytes:ledger.host_bytes)+=grain_;check(cuMemMap(ptr_+i*grain_,grain_,0,c.handle,0),"map");c.mapped=true;}
   CUmemAccessDesc access{};access.location=dp.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;check(cuMemSetAccess(ptr_,bytes_,&access,1),"device access");
  }catch(...){clear();throw;}
 }
 ~Region(){clear();}
 CUdeviceptr data()const{return ptr_;}size_t bytes()const{return bytes_;}size_t granularity()const{return grain_;}
 void copy_from_host(size_t offset,const void*source,size_t size){if(offset>bytes_||size>bytes_-offset)throw std::runtime_error("copy outside mapped region");check(cuMemcpyHtoD(ptr_+offset,source,size),"populate mixed region");}
};
}
