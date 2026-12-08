#include <cuvs/neighbors/ivf_flat.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <cstdio>
#include <memory>
#include <vector>
using I=int64_t;namespace iv=cuvs::neighbors::ivf_flat;
static rmm::mr::cuda_memory_resource up;
static std::unique_ptr<rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>> pool;
static std::unique_ptr<rmm::mr::statistics_resource_adaptor<rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>>> stats;
struct Context {raft::device_resources res;std::unique_ptr<iv::index<float,I>> idx;cudaStream_t st;};
extern "C" unsigned long long live_bytes(){return stats?stats->get_bytes_counter().value:0;}
extern "C" unsigned long long peak_bytes(){return stats?stats->get_bytes_counter().peak:0;}
extern "C" unsigned long long reserved_bytes(){return pool?pool->pool_size():0;}
extern "C" void* import_index(const float*x,const I*ids,const I*sizes,const I*offsets,const float*centers,void*stream){try{
 pool=std::make_unique<rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>>(&up,64ULL<<20,12ULL<<30);stats=std::make_unique<rmm::mr::statistics_resource_adaptor<rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>>>(pool.get());rmm::mr::set_current_device_resource(stats.get());
 auto*c=new Context;c->st=(cudaStream_t)stream;raft::resource::set_cuda_stream(c->res,rmm::cuda_stream_view(c->st));
 iv::index_params p;p.n_lists=4096;p.metric=cuvs::distance::DistanceType::InnerProduct;p.adaptive_centers=false;p.conservative_memory_allocation=true;p.add_data_on_build=false;
 c->idx=std::make_unique<iv::index<float,I>>(c->res,p,200);iv::helpers::reset_index(c->res,c->idx.get());
 cudaMemcpyAsync(c->idx->centers().data_handle(),centers,4096*200*sizeof(float),cudaMemcpyDeviceToDevice,c->st);
 std::vector<uint32_t> sz(4096);iv::list_spec<uint32_t,float,I> spec(200,true);
 for(int l=0;l<4096;l++){sz[l]=sizes[l];if(!sz[l])continue;cuvs::neighbors::ivf::resize_list(c->res,c->idx->lists()[l],spec,sz[l],uint32_t(0));
  iv::helpers::codepacker::pack(c->res,raft::make_device_matrix_view<const float,uint32_t>(x+offsets[l]*200,sz[l],200),c->idx->veclen(),0,c->idx->lists()[l]->data.view());
  cudaMemcpyAsync(c->idx->lists()[l]->indices_ptr(),ids+offsets[l],sz[l]*sizeof(I),cudaMemcpyDeviceToDevice,c->st);
 }
 cudaMemcpyAsync(c->idx->list_sizes().data_handle(),sz.data(),4096*sizeof(uint32_t),cudaMemcpyHostToDevice,c->st);iv::helpers::recompute_internal_state(c->res,c->idx.get());cudaStreamSynchronize(c->st);
 if(c->idx->size()!=10000000)throw std::runtime_error("index size differs");return c;
 }catch(std::exception const&e){fprintf(stderr,"IMPORT ERROR %s\n",e.what());return nullptr;}}
extern "C" int search_index(void*h,const float*q,I*out,float*dist,int B,int probes){try{auto*c=(Context*)h;iv::search_params p;p.n_probes=probes;iv::search(c->res,p,*c->idx,raft::make_device_matrix_view<const float,I>(q,B,200),raft::make_device_matrix_view<I,I>(out,B,10),raft::make_device_matrix_view<float,I>(dist,B,10));return 0;}catch(std::exception const&e){fprintf(stderr,"SEARCH ERROR %s\n",e.what());return -1;}}
__global__ void audit_kernel(const float*x,const I*ids,const I*sizes,const I*off,float*const*data,I*const*index_ids,const uint32_t*sz,int veclen,unsigned long long*errors){int l=blockIdx.x,n=sizes[l];if(threadIdx.x==0&&sz[l]!=n)atomicAdd(errors,1ULL);for(I i=threadIdx.x;i<I(n)*200;i+=blockDim.x){int r=i/200,d=i%200;I packed=I(r/32)*32*200+(d/veclen)*32*veclen+(r%32)*veclen+d%veclen;if(__float_as_uint(data[l][packed])!=__float_as_uint(x[off[l]*200+i]))atomicAdd(errors,1ULL);}for(int r=threadIdx.x;r<n;r+=blockDim.x)if(index_ids[l][r]!=ids[off[l]+r])atomicAdd(errors,1ULL);}
extern "C" int audit_index(void*h,const float*x,const I*ids,const I*sizes,const I*off,unsigned long long*errors){auto*c=(Context*)h;audit_kernel<<<4096,256,0,c->st>>>(x,ids,sizes,off,c->idx->data_ptrs().data_handle(),c->idx->inds_ptrs().data_handle(),c->idx->list_sizes().data_handle(),c->idx->veclen(),errors);return cudaGetLastError();}
