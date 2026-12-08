#pragma once
#include "mixed_vmm.hpp"
#include <rmm/mr/cuda_memory_resource.hpp>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <optional>
#include <cstdio>
namespace budget_vmm {
// CPU-compiled integration adapter, runtime validation pending. No hidden managed memory.
class Resource {
 struct Pending{size_t bytes;std::vector<bool> pages;std::string label;};
 struct Allocation{size_t requested,charged;std::unique_ptr<Region> region;};
 struct State {
  Ledger ledger;CUdevice device;int numa;size_t peak_device=0,peak_host=0;
  rmm::mr::cuda_memory_resource upstream;std::mutex mutex;
  std::optional<Pending> next;std::unordered_map<void*,Allocation> live;
  State(CUdevice d,int n,size_t gpu,size_t host):ledger{0,0,gpu,host},device(d),numa(n){}
 };
 std::shared_ptr<State>s_;
 void record_peak(){s_->peak_device=std::max(s_->peak_device,s_->ledger.device_bytes);s_->peak_host=std::max(s_->peak_host,s_->ledger.host_bytes);}
 public:
 Resource(CUdevice d,int numa,size_t device_limit=2ULL<<30,size_t host_limit=16ULL<<30):s_(std::make_shared<State>(d,numa,device_limit,host_limit)){}
 void arm_next(size_t exact_bytes,std::vector<bool> placement,std::string label){std::lock_guard<std::mutex>l(s_->mutex);if(s_->next)throw std::runtime_error("unconsumed VMM allocation plan");s_->next=Pending{exact_bytes,std::move(placement),std::move(label)};}
 void assert_consumed()const{std::lock_guard<std::mutex>l(s_->mutex);if(s_->next)throw std::runtime_error("expected VMM allocation did not occur");}
 Ledger usage()const{std::lock_guard<std::mutex>l(s_->mutex);return s_->ledger;}
 size_t peak_device()const{std::lock_guard<std::mutex>l(s_->mutex);return s_->peak_device;}
 size_t peak_host()const{std::lock_guard<std::mutex>l(s_->mutex);return s_->peak_host;}
 // Additional non-resource pinned staging must call this before allocation, release afterwards.
 void reserve_external_host(size_t bytes){std::lock_guard<std::mutex>l(s_->mutex);if(bytes>s_->ledger.host_limit-s_->ledger.host_bytes)throw std::bad_alloc();s_->ledger.host_bytes+=bytes;record_peak();}
 void release_external_host(size_t bytes){std::lock_guard<std::mutex>l(s_->mutex);if(bytes>s_->ledger.host_bytes)throw std::runtime_error("host ledger underflow");s_->ledger.host_bytes-=bytes;}
 void* allocate(cuda::stream_ref stream,size_t bytes,size_t alignment=256){
  std::lock_guard<std::mutex>l(s_->mutex);
  if(bytes==0){if(s_->next)throw std::runtime_error("zero allocation with pending VMM plan");return nullptr;}
  if(s_->next){
   auto plan=std::move(*s_->next);s_->next.reset();if(bytes!=plan.bytes)throw std::runtime_error("next allocation shape mismatch for "+plan.label);
   auto region=std::make_unique<Region>(s_->device,s_->numa,bytes,plan.pages,s_->ledger);
   void*p=reinterpret_cast<void*>(region->data());if(reinterpret_cast<uintptr_t>(p)%alignment)throw std::runtime_error("VMM alignment mismatch");
   s_->live.emplace(p,Allocation{bytes,0,std::move(region)});record_peak();return p;
  }
  if(bytes>SIZE_MAX-255)throw std::bad_alloc();size_t charge=(bytes+255)/256*256;
  if(charge>s_->ledger.device_limit-s_->ledger.device_bytes)throw std::bad_alloc();
  void*p=s_->upstream.allocate(stream,bytes,alignment);
  try{s_->live.emplace(p,Allocation{bytes,charge,nullptr});}catch(...){s_->upstream.deallocate(stream,p,bytes,alignment);throw;}
  s_->ledger.device_bytes+=charge;record_peak();return p;
 }
 void* allocate_sync(size_t bytes,size_t alignment=256){return allocate(cuda::stream_ref{cudaStreamLegacy},bytes,alignment);}
 void deallocate(cuda::stream_ref stream,void*p,size_t bytes,size_t alignment=256)noexcept{
  if(!p)return;std::lock_guard<std::mutex>l(s_->mutex);auto it=s_->live.find(p);
  if(it==s_->live.end()||it->second.requested!=bytes){std::fputs("FATAL mixed resource deallocation mismatch\n",stderr);std::terminate();}
  if(it->second.region){if(cudaDeviceSynchronize()!=cudaSuccess)std::terminate();it->second.region.reset();}
  else{s_->upstream.deallocate(stream,p,bytes,alignment);s_->ledger.device_bytes-=it->second.charged;}
  s_->live.erase(it);
 }
 void deallocate_sync(void*p,size_t bytes,size_t alignment=256)noexcept{deallocate(cuda::stream_ref{cudaStreamLegacy},p,bytes,alignment);}
 friend void get_property(const Resource&,cuda::mr::device_accessible)noexcept{}
 bool operator==(const Resource&o)const noexcept{return s_==o.s_;}
 bool operator!=(const Resource&o)const noexcept{return !(*this==o);}
};
static_assert(cuda::mr::resource_with<Resource,cuda::mr::device_accessible>);
static_assert(cuda::mr::synchronous_resource_with<Resource,cuda::mr::device_accessible>);
}
