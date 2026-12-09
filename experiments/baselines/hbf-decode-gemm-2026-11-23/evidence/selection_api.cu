#include <cuvs/selection/select_k.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <cstdio>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
static rmm::mr::cuda_memory_resource upstream;
static rmm::mr::limiting_resource_adaptor<rmm::mr::cuda_memory_resource> limited(&upstream,64ULL<<20);
static rmm::mr::pool_memory_resource<decltype(limited)> pool(&limited,32ULL<<20,64ULL<<20);
static rmm::mr::statistics_resource_adaptor<decltype(pool)> stats(&pool);
extern "C" unsigned long long scratch_peak(){return stats.get_bytes_counter().peak;}
extern "C" void* make_handle(void* stream){rmm::mr::set_current_device_resource(&stats);auto*r=new raft::device_resources;raft::resource::set_cuda_stream(*r,rmm::cuda_stream_view((cudaStream_t)stream));return r;}
extern "C" int api_select(void*h,const float*x,float*v,int*i,long long rows,int cols,int k,int algo){try{auto&r=*static_cast<raft::device_resources*>(h);cuvs::selection::select_k(r,raft::make_device_matrix_view<const float,int64_t>(x,rows,cols),std::nullopt,raft::make_device_matrix_view<float,int64_t>(v,rows,k),raft::make_device_matrix_view<int,int64_t>(i,rows,k),false,false,static_cast<cuvs::selection::SelectAlgo>(algo));return 0;}catch(std::exception const&e){fprintf(stderr,"select_k failed: %s\n",e.what());return -1;}}
