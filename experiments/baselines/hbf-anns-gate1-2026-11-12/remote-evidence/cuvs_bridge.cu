#include <memory>
// Calls the official cuVS 26.10 C++ API; no replacement quantizer or search kernel.
#include <cuvs/neighbors/ivf_pq.hpp>
#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <rmm/device_uvector.hpp>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <exception>
#include <cstdio>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <optional>
#include <algorithm>
#include <random>
static thread_local std::string last_error;
extern "C" const char* cuvs_error(){return last_error.c_str();}
static std::optional<rmm::mr::statistics_resource_adaptor> memory_stats;
static size_t initial_cuda_used=0, rmm_limit=0;
extern "C" int cuvs_budget_begin(size_t total_budget){
 try {
  if(memory_stats)return 0;
  if(cudaFree(nullptr)!=cudaSuccess)throw std::runtime_error("CUDA context initialization failed");
  size_t f,t;if(cudaMemGetInfo(&f,&t)!=cudaSuccess)throw std::runtime_error("CUDA memory query failed");
  initial_cuda_used=t-f;const size_t reserve=128ull*1024*1024;
  if(total_budget<=initial_cuda_used+reserve)throw std::runtime_error("context already exceeds GPU budget");
  rmm_limit=total_budget-initial_cuda_used-reserve;
  memory_stats.emplace(rmm::mr::limiting_resource_adaptor(rmm::mr::cuda_memory_resource{},rmm_limit));
  rmm::mr::set_current_device_resource(*memory_stats);return 0;
 }catch(std::exception const& e){last_error=e.what();return -1;}
}
extern "C" int cuvs_rmm_stats(size_t* current,size_t* peak,size_t* baseline,size_t* limit){
 if(!memory_stats)return -1;auto c=memory_stats->get_bytes_counter();*current=c.value;*peak=c.peak;*baseline=initial_cuda_used;*limit=rmm_limit;return 0;
}
struct Searcher {
 raft::device_resources handle;
 std::unique_ptr<cuvs::neighbors::ivf_pq::index<int64_t>> pq;
 std::unique_ptr<cuvs::neighbors::ivf_rabitq::index<int64_t>> rq;
 int dim, maxbatch, maxk;
 rmm::device_uvector<float> q,d;
 rmm::device_uvector<int64_t> ids;
 Searcher(int dim_,int b,int k):dim(dim_),maxbatch(b),maxk(k),q((size_t)b*dim_,raft::resource::get_cuda_stream(handle)),d((size_t)b*k,raft::resource::get_cuda_stream(handle)),ids((size_t)b*k,raft::resource::get_cuda_stream(handle)) {
  // Default huge pools are not appropriate under the experiment's small budget.
  raft::resource::set_workspace_to_global_resource(handle, size_t(256)*1024*1024);
 }
};
extern "C" int cuvs_build(const char* kind,const float* data,int64_t n,int dim,int lists,int bits,const char* path){
 try {
  if(cuvs_budget_begin(2ull*1024*1024*1024))throw std::runtime_error(last_error);
  raft::device_resources h;
  raft::resource::set_workspace_to_global_resource(h,size_t(512)*1024*1024);
  auto host=raft::make_host_matrix_view<const float,int64_t>(data,n,dim);
  if(std::string(kind)=="rabitq"){
   cuvs::neighbors::ivf_rabitq::index_params p;p.n_lists=lists;p.bits_per_dim=bits;p.max_train_points_per_cluster=64;p.force_streaming=true;p.streaming_batch_size=32768;
   auto idx=cuvs::neighbors::ivf_rabitq::build(h,p,host);cuvs::neighbors::ivf_rabitq::serialize(h,path,idx);
  }else if(std::string(kind)=="pq"){
   cuvs::neighbors::ivf_pq::index_params p;p.n_lists=lists;p.pq_bits=8;p.pq_dim=bits;
   p.add_data_on_build=false;p.kmeans_trainset_fraction=1.0;
   const int64_t train_n=std::min<int64_t>(n,262144);std::vector<float> training((size_t)train_n*dim);std::mt19937_64 rng(732);
   for(int64_t i=0;i<train_n;++i){int64_t j=rng()%n;std::copy_n(data+j*dim,dim,training.data()+i*dim);}
   auto train=raft::make_host_matrix_view<const float,int64_t>(training.data(),train_n,dim);
   auto idx=cuvs::neighbors::ivf_pq::build(h,p,train);
   for(int64_t first=0;first<n;first+=32768){
    int64_t count=std::min<int64_t>(32768,n-first);std::vector<int64_t> id(count);for(int64_t i=0;i<count;++i)id[i]=first+i;
    auto data_chunk=raft::make_host_matrix_view<const float,int64_t>(data+first*dim,count,dim);
    auto id_chunk=raft::make_host_vector_view<const int64_t,int64_t>(id.data(),count);
    cuvs::neighbors::ivf_pq::extend(h,data_chunk,std::optional{id_chunk},&idx);raft::resource::sync_stream(h);
   }
   cuvs::neighbors::ivf_pq::serialize(h,path,idx);
  }else throw std::runtime_error("unsupported kind");
  raft::resource::sync_stream(h);return 0;
 }catch(std::exception const& e){last_error=e.what();return -1;}
}
extern "C" void* cuvs_open(const char* kind,const char* path,int dim,int batch,int k){
 try {
  if(cuvs_budget_begin(2ull*1024*1024*1024))throw std::runtime_error(last_error);
  auto p=std::make_unique<Searcher>(dim,batch,k);
  if(std::string(kind)=="rabitq"){
   p->rq=std::make_unique<cuvs::neighbors::ivf_rabitq::index<int64_t>>(p->handle);cuvs::neighbors::ivf_rabitq::deserialize(p->handle,path,p->rq.get());
   if(p->rq->dim()!=dim)throw std::runtime_error("index dimension mismatch");
  }else if(std::string(kind)=="pq"){
   p->pq=std::make_unique<cuvs::neighbors::ivf_pq::index<int64_t>>(p->handle);cuvs::neighbors::ivf_pq::deserialize(p->handle,path,p->pq.get());
   if(p->pq->dim()!=dim)throw std::runtime_error("index dimension mismatch");
  }else throw std::runtime_error("unsupported kind");
  raft::resource::sync_stream(p->handle);return p.release();
 }catch(std::exception const& e){last_error=e.what();return nullptr;}
}
extern "C" int cuvs_search(void* ptr,const float* hostq,int batch,int k,int probes,int mode,int64_t* hostids,float* hostdist){
 try{
  auto& s=*(Searcher*)ptr;if(batch<1||batch>s.maxbatch||k<1||k>s.maxk)throw std::runtime_error("search shape exceeds preallocated state");
  auto stream=raft::resource::get_cuda_stream(s.handle);
  if(cudaMemcpyAsync(s.q.data(),hostq,(size_t)batch*s.dim*4,cudaMemcpyHostToDevice,stream.get())!=cudaSuccess)throw std::runtime_error("query H2D failed");
  auto q=raft::make_device_matrix_view<const float,int64_t>(s.q.data(),batch,s.dim);
  auto ids=raft::make_device_matrix_view<int64_t,int64_t>(s.ids.data(),batch,k);
  auto ds=raft::make_device_matrix_view<float,int64_t>(s.d.data(),batch,k);
  if(s.rq){cuvs::neighbors::ivf_rabitq::search_params p;p.n_probes=probes;p.mode=static_cast<cuvs::neighbors::ivf_rabitq::search_mode>(mode);cuvs::neighbors::ivf_rabitq::search(s.handle,p,*s.rq,q,ids,ds);}
  else{cuvs::neighbors::ivf_pq::search_params p;p.n_probes=probes;cuvs::neighbors::ivf_pq::search(s.handle,p,*s.pq,q,ids,ds);}
  if(cudaMemcpyAsync(hostids,s.ids.data(),(size_t)batch*k*8,cudaMemcpyDeviceToHost,stream.get())!=cudaSuccess||cudaMemcpyAsync(hostdist,s.d.data(),(size_t)batch*k*4,cudaMemcpyDeviceToHost,stream.get())!=cudaSuccess)throw std::runtime_error("candidate D2H failed");
  raft::resource::sync_stream(s.handle);return 0;
 }catch(std::exception const& e){last_error=e.what();return -1;}
}
extern "C" int cuvs_memory(size_t* used,size_t* total){size_t f=0,t=0;if(cudaMemGetInfo(&f,&t)!=cudaSuccess)return -1;*used=t-f;*total=t;return 0;}
extern "C" void cuvs_close(void* p){delete (Searcher*)p;}
