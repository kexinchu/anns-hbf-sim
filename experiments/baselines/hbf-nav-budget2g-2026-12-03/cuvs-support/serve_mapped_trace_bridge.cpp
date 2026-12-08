#include <trace_capture.cuh>
#include <fstream>
#include <cuvs/neighbors/cagra.hpp>
#include "mixed_resource.hpp"
#include <rmm/mr/per_device_resource.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <memory>
#include <string>
#include <cstring>
#include <fstream>
#include <cstdlib>
namespace n=cuvs::neighbors;
using Owner=n::device_vpq_dataset<half,int64_t>;
using Index=n::cagra::device_pq_index<float,uint32_t,half>;
thread_local std::string error;
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
using TS=n::cagra::detail::hbf_trace_state;
using TE=n::cagra::detail::hbf_trace_event;
struct State{
 std::unique_ptr<raft::device_matrix<TS,int64_t>> trace;TE* trace_host=nullptr;size_t trace_capacity=0;uint32_t trace_qbase=0;
 budget_vmm::Resource resource;raft::resources res;
 std::unique_ptr<raft::device_matrix<uint32_t,int64_t>> graph;
 std::unique_ptr<Owner> owner;std::unique_ptr<Index> index;
 size_t grain;int64_t rows=0;
 State(CUdevice dev):resource(dev,0,(2ULL<<30)-(64ULL<<20),16ULL<<30){
  CUmemAllocationProp dp{},hp{};dp.type=hp.type=CU_MEM_ALLOCATION_TYPE_PINNED;dp.location={CU_MEM_LOCATION_TYPE_DEVICE,dev};hp.location={CU_MEM_LOCATION_TYPE_HOST_NUMA,0};size_t dg,hg;budget_vmm::check(cuMemGetAllocationGranularity(&dg,&dp,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"device grain");budget_vmm::check(cuMemGetAllocationGranularity(&hg,&hp,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"host grain");grain=std::lcm(dg,hg);
 }
 template<class T,class I=int64_t> auto load(std::string path,int64_t hot_chunks=-1){
  int fd=open(path.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("matrix open");struct stat st{};fstat(fd,&st);uint64_t h[3];if(read(fd,h,24)!=24||!h[0]||!h[1]||h[2]!=sizeof(T)||st.st_size!=int64_t(24+h[0]*h[1]*sizeof(T)))throw std::runtime_error("matrix schema");
  void* map=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);if(map==MAP_FAILED)throw std::runtime_error("matrix mmap");size_t bytes=h[0]*h[1]*sizeof(T);
  if(hot_chunks>=0){size_t chunks=(bytes+grain-1)/grain;if(size_t(hot_chunks)>chunks)throw std::runtime_error("too many hot chunks");std::vector<bool> placement(chunks,false);
   const char* selected=std::getenv(path.ends_with("/graph.matrix")?"NAV_GRAPH_CHUNKS":"NAV_CODE_CHUNKS");
   if(selected&&*selected){std::ifstream in(selected);if(!in)throw std::runtime_error("placement open");uint64_t id;int64_t count=0;while(in>>id){if(id>=chunks||placement[id])throw std::runtime_error("placement range/duplicate");placement[id]=true;++count;}if(!in.eof()||count!=hot_chunks)throw std::runtime_error("placement count/format");}
   else for(int64_t j=0;j<hot_chunks;j++)placement[(uint64_t(j)*chunks)/hot_chunks]=true;
   resource.arm_next(bytes,std::move(placement),path);}
  auto a=raft::make_device_matrix<T,I>(res,I(h[0]),I(h[1]));if(hot_chunks>=0)resource.assert_consumed();
  for(size_t off=0;off<bytes;off+=64ULL<<20){size_t count=std::min<size_t>(bytes-off,64ULL<<20);ck(cudaMemcpy((char*)a.data_handle()+off,(char*)map+24+off,count,cudaMemcpyHostToDevice));}
  munmap(map,st.st_size);close(fd);return a;
 }
};
extern "C" {
const char* nav_error(){return error.c_str();}
void* nav_create(const char* graphdir,const char* pqdir,int64_t graph_chunks,int64_t code_chunks){try{
 ck(cudaFree(nullptr));CUdevice dev;budget_vmm::check(cuDeviceGet(&dev,0),"device");auto s=std::make_unique<State>(dev);rmm::mr::set_current_device_resource(s->resource);
 auto g=s->load<uint32_t>(std::string(graphdir)+"/graph.matrix",graph_chunks);s->rows=g.extent(0);s->graph=std::make_unique<decltype(g)>(std::move(g));
 auto vq=s->load<half,uint32_t>(std::string(pqdir)+"/vq.matrix");auto pq=s->load<half,uint32_t>(std::string(pqdir)+"/pq.matrix");auto codes=s->load<uint8_t>(std::string(pqdir)+"/codes.matrix",code_chunks);
 if(codes.extent(0)!=s->rows||vq.extent(1)!=512||vq.extent(0)==0||pq.extent(0)!=256||(pq.extent(1)!=4&&pq.extent(1)!=8)||codes.extent(1)!=512/pq.extent(1)+4)throw std::runtime_error("cross-matrix PQ/graph shape contract");
 s->owner=std::make_unique<Owner>(std::move(vq),std::move(pq),std::move(codes));s->index=std::make_unique<Index>(s->res,cuvs::distance::DistanceType::L2Expanded,s->owner->as_dataset_view(),raft::make_const_mdspan(s->graph->view()));ck(cudaDeviceSynchronize());return s.release();
 }catch(std::exception const&e){error=e.what();return nullptr;}}
void* nav_allocate(void* handle,size_t bytes,uintptr_t stream){try{return ((State*)handle)->resource.allocate(cuda::stream_ref{(cudaStream_t)stream},bytes,256);}catch(std::exception const&e){error=e.what();return nullptr;}}
int nav_free(void* handle,void* ptr,size_t bytes,uintptr_t stream){try{((State*)handle)->resource.deallocate(cuda::stream_ref{(cudaStream_t)stream},ptr,bytes,256);return 0;}catch(std::exception const&e){error=e.what();return -1;}}
int nav_search(void* handle,const float* q,uint32_t* ids,float* distances,int64_t b,int64_t k,size_t itop,size_t width,int algo){try{
 auto&s=*(State*)handle;n::cagra::search_params p;if(s.trace){if(algo!=0||width<1)throw std::runtime_error("trace requires MULTI_CTA positive width");p.hbf_trace_state=s.trace->data_handle();p.hbf_trace_query_base=0;}p.algo=algo==0?n::cagra::search_algo::MULTI_CTA:n::cagra::search_algo::SINGLE_CTA;p.itopk_size=itop;p.search_width=width;
 n::cagra::search(s.res,p,*s.index,raft::make_device_matrix_view<const float,int64_t>(q,b,512),raft::make_device_matrix_view<uint32_t,int64_t>(ids,b,k),raft::make_device_matrix_view<float,int64_t>(distances,b,k));ck(cudaDeviceSynchronize());return 0;
 }catch(std::exception const&e){error=e.what();return -1;}}
int nav_stats(void* handle,uint64_t* out){try{auto&s=*(State*)handle;auto u=s.resource.usage();out[0]=u.device_bytes;out[1]=u.host_bytes;out[2]=s.resource.peak_device();out[3]=s.grain;size_t free,total;ck(cudaMemGetInfo(&free,&total));out[4]=total-free;out[5]=s.resource.peak_host();return 0;}catch(std::exception const&e){error=e.what();return -1;}}
int nav_host_reserve(void* handle,size_t bytes){try{((State*)handle)->resource.reserve_external_host(bytes);return 0;}catch(std::exception const&e){error=e.what();return -1;}}
void nav_host_release(void* handle,size_t bytes){((State*)handle)->resource.release_external_host(bytes);}

int nav_trace_init(void*handle,size_t capacity){try{
 auto&s=*(State*)handle;if(s.trace||!capacity)throw std::runtime_error("trace initialize once with positive capacity");
 if(capacity>SIZE_MAX/sizeof(TE))throw std::runtime_error("trace size overflow");
 s.resource.reserve_external_host(capacity*sizeof(TE));
 ck(cudaHostAlloc((void**)&s.trace_host,capacity*sizeof(TE),cudaHostAllocMapped));
 s.trace_capacity=capacity;s.trace=std::make_unique<raft::device_matrix<TS,int64_t>>(raft::make_device_matrix<TS,int64_t>(s.res,1,1));
 return 0;}catch(std::exception const&e){error=e.what();return -1;}}
int nav_trace_reset(void*handle,uint32_t query_base){try{
 auto&s=*(State*)handle;if(!s.trace)throw std::runtime_error("trace not initialized");ck(cudaDeviceSynchronize());
 void*device_events=nullptr;ck(cudaHostGetDevicePointer(&device_events,s.trace_host,0));
 TS state{(TE*)device_events,s.trace_capacity,0,0,query_base};s.trace_qbase=query_base;
 ck(cudaMemcpy(s.trace->data_handle(),&state,sizeof(state),cudaMemcpyHostToDevice));return 0;
 }catch(std::exception const&e){error=e.what();return -1;}}
int nav_trace_save(void*handle,const char*path,uint32_t batch,uint64_t*out){try{
 auto&s=*(State*)handle;ck(cudaDeviceSynchronize());TS state;
 ck(cudaMemcpy(&state,s.trace->data_handle(),sizeof(state),cudaMemcpyDeviceToHost));
 if(state.overflow||state.count>s.trace_capacity)throw std::runtime_error("trace overflow rejects whole batch");
 if(access(path,F_OK)==0)throw std::runtime_error("trace output must be fresh");
 std::vector<bool> graph_queries(batch,false),code_queries(batch,false);
 size_t graphs=0,codes=0;for(size_t i=0;i<state.count;i++){auto&e=s.trace_host[i];
 if(e.query<s.trace_qbase||e.query>=s.trace_qbase+batch||e.node>=s.rows||(e.type!=1&&e.type!=2)||(e.type==1&&e.round==0))throw std::runtime_error("trace event identity/range invalid");
 graphs+=e.type==1;codes+=e.type==2;if(e.type==1)graph_queries[e.query-s.trace_qbase]=true;else code_queries[e.query-s.trace_qbase]=true;}
 for(uint32_t q=0;q<batch;q++)if(!graph_queries[q]||!code_queries[q])throw std::runtime_error("trace per-query coverage missing");
 if(!graphs||!codes)throw std::runtime_error("empty trace event family");
 std::ofstream f(path,std::ios::binary);f.write((char*)s.trace_host,state.count*sizeof(TE));if(!f)throw std::runtime_error("trace output failure");
 out[0]=state.count;out[1]=graphs;out[2]=codes;return 0;
 }catch(std::exception const&e){error=e.what();return -1;}}
void nav_destroy(void* handle){cudaDeviceSynchronize();delete (State*)handle;}
}
