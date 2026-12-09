#include <cuvs/neighbors/ivf_flat.hpp>
#include <raft/core/device_resources.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <cstdio>
namespace f=cuvs::neighbors::ivf_flat;
static rmm::mr::cuda_memory_resource up;
static rmm::mr::limiting_resource_adaptor<decltype(up)> lim(&up,32ULL<<30);
static rmm::mr::statistics_resource_adaptor<decltype(lim)> stats(&lim);
struct Context {raft::device_resources res;f::index<float,int64_t>* idx;};
extern "C" uint64_t memory_current(){return stats.get_bytes_counter().value;}
extern "C" uint64_t memory_peak(){return stats.get_bytes_counter().peak;}
extern "C" void* create(const float*centers,void*stream){try{
 rmm::mr::set_current_device_resource(&stats);auto*c=new Context;
 raft::resource::set_cuda_stream(c->res,rmm::cuda_stream_view((cudaStream_t)stream));
 f::index_params p;p.n_lists=4096;p.metric=cuvs::distance::DistanceType::InnerProduct;p.adaptive_centers=false;p.conservative_memory_allocation=true;
 c->idx=new f::index<float,int64_t>(c->res,p,200);f::helpers::reset_index(c->res,c->idx);
 cudaMemcpyAsync(c->idx->centers().data_handle(),centers,4096*200*sizeof(float),cudaMemcpyHostToDevice,(cudaStream_t)stream);
 return c;
 }catch(std::exception const&e){fprintf(stderr,"create: %s\n",e.what());return nullptr;}}
extern "C" int add_list(void*h,int l,int n,const float*x,const int64_t*ids){try{
 auto&c=*static_cast<Context*>(h);auto st=raft::resource::get_cuda_stream(c.res);auto spec=f::list_spec<uint32_t,float,int64_t>{200,true};
 cuvs::neighbors::ivf::resize_list(c.res,c.idx->lists()[l],spec,(uint32_t)n,0);
 uint32_t sz=n;cudaMemcpyAsync(c.idx->list_sizes().data_handle()+l,&sz,4,cudaMemcpyHostToDevice,st);
 cudaMemcpyAsync(c.idx->lists()[l]->indices.data_handle(),ids,n*8,cudaMemcpyHostToDevice,st);
 f::helpers::codepacker::pack(c.res,raft::make_device_matrix_view<const float,uint32_t>(x,n,200),c.idx->veclen(),0,c.idx->lists()[l]->data.view());
 cudaStreamSynchronize(st);return 0;
 }catch(std::exception const&e){fprintf(stderr,"add_list: %s\n",e.what());return -1;}}
extern "C" int audit_list(void*h,int l,int n,float*x,int64_t*ids){try{
 auto&c=*static_cast<Context*>(h);auto st=raft::resource::get_cuda_stream(c.res);
 f::helpers::codepacker::unpack(c.res,raft::make_const_mdspan(c.idx->lists()[l]->data.view()),c.idx->veclen(),0,raft::make_device_matrix_view<float,uint32_t>(x,n,200));
 cudaMemcpyAsync(ids,c.idx->lists()[l]->indices.data_handle(),n*8,cudaMemcpyDeviceToHost,st);cudaStreamSynchronize(st);return 0;
 }catch(std::exception const&e){fprintf(stderr,"audit: %s\n",e.what());return -1;}}
extern "C" int finish(void*h){try{auto&c=*static_cast<Context*>(h);f::helpers::recompute_internal_state(c.res,c.idx);return 0;}catch(std::exception const&e){fprintf(stderr,"finish: %s\n",e.what());return -1;}}
extern "C" int search(void*h,const float*q,int b,int np,int64_t*ids,float*dist){try{
 auto&c=*static_cast<Context*>(h);f::search_params p;p.n_probes=np;
 f::search(c.res,p,*c.idx,raft::make_device_matrix_view<const float,int64_t>(q,b,200),raft::make_device_matrix_view<int64_t,int64_t>(ids,b,10),raft::make_device_matrix_view<float,int64_t>(dist,b,10));return 0;
 }catch(std::exception const&e){fprintf(stderr,"search: %s\n",e.what());return -1;}}
