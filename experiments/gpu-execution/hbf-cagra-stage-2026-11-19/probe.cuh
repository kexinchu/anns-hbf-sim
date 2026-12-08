#include "search_plain.cuh"
#include "compute_distance_standard-impl.cuh"
#include "instrument.cuh"
#include "search_stage.cuh"
#include "search_traffic.cuh"
#include "cache.cuh"
#include "search_cache.cuh"
#include "search_cache_verify.cuh"
using ProbeDescriptor=cuvs::neighbors::cagra::detail::dataset_descriptor_base_t<float,uint32_t,float>;
using ProbeFilter=cuvs::neighbors::filtering::none_sample_filter;
static unsigned long long* host_tick_device=nullptr;static uint32_t* host_visit_device=nullptr;static uint32_t* host_count_device=nullptr;static size_t probe_capacity=0;
void reserve_probe(size_t ctas){if(probe_capacity>=ctas)return;if(host_tick_device)cudaFree(host_tick_device);if(host_visit_device)cudaFree(host_visit_device);if(host_count_device)cudaFree(host_count_device);CK(cudaMalloc(&host_tick_device,ctas*32*NSTAGE*8));CK(cudaMalloc(&host_visit_device,ctas*VCAP*4));CK(cudaMalloc(&host_count_device,ctas*4*4));CK(cudaMemcpyToSymbol(stage_ticks,&host_tick_device,sizeof(host_tick_device)));CK(cudaMemcpyToSymbol(visit_ids,&host_visit_device,sizeof(host_visit_device)));CK(cudaMemcpyToSymbol(visit_counts,&host_count_device,sizeof(host_count_device)));probe_capacity=ctas;}
void dump_probe(std::string label,int B,std::string variant){
 if(variant=="stage"){std::vector<unsigned long long> a(B*8*32*NSTAGE);CK(cudaMemcpy(a.data(),host_tick_device,a.size()*8,cudaMemcpyDeviceToHost));std::ofstream f(label+".ticks",std::ios::binary);f.write((char*)a.data(),a.size()*8);}
 if(variant=="traffic"){std::vector<uint32_t> counts(B*8*4);CK(cudaMemcpy(counts.data(),host_count_device,counts.size()*4,cudaMemcpyDeviceToHost));std::ofstream c(label+".counts",std::ios::binary);c.write((char*)counts.data(),counts.size()*4);std::ofstream f(label+".visits",std::ios::binary);std::vector<uint32_t> ids(VCAP);for(int i=0;i<B*8;i++){if(counts[i*4]>VCAP)throw std::runtime_error("visit log overflow");CK(cudaMemcpy(ids.data(),host_visit_device+(size_t)i*VCAP,counts[i*4]*4,cudaMemcpyDeviceToHost));f.write((char*)ids.data(),counts[i*4]*4);}}
}
static std::vector<std::pair<void*,void*>> score_allocations;
void release_probe(void*d){for(auto it=score_allocations.begin();it!=score_allocations.end();++it)if(it->first==d){cudaFree(it->second);score_allocations.erase(it);break;}cudaFree(d);}
__global__ void rebind_descriptor(ProbeDescriptor* d,void*cache){
 using namespace cuvs::neighbors::cagra::detail;
 using T=standard_dataset_descriptor_t<cuvs::distance::DistanceType::InnerProduct,16,256,float,uint32_t,float>;
 d->setup_workspace_impl=reinterpret_cast<ProbeDescriptor::setup_workspace_type*>(&setup_workspace_standard<T>);
 d->compute_distance_impl=&compute_distance_standard<T>;
 d->extra_ptr3=cache;
}
void* patch_search(cudaGraph_t graph){
 if(!getenv("SEARCH_VARIANT"))return nullptr;void* owned=nullptr;
 size_t n=0;CK(cudaGraphGetNodes(graph,nullptr,&n));std::vector<cudaGraphNode_t> nodes(n);CK(cudaGraphGetNodes(graph,nodes.data(),&n));int found=0;
 for(auto node:nodes){cudaGraphNodeType t;CK(cudaGraphNodeGetType(node,&t));if(t!=cudaGraphNodeTypeKernel)continue;cudaKernelNodeParams p{};CK(cudaGraphKernelNodeGetParams(node,&p));if(!p.sharedMemBytes)continue;
  if(p.gridDim.x!=8||*(uint32_t*)p.kernelParams[5]!=64||*(uint32_t*)p.kernelParams[14]!=32)throw std::runtime_error("unexpected search shape");
  auto old=*(ProbeDescriptor**)p.kernelParams[2];alignas(ProbeDescriptor) unsigned char raw[sizeof(ProbeDescriptor)];CK(cudaMemcpy(raw,old,sizeof(raw),cudaMemcpyDeviceToHost));auto h=reinterpret_cast<ProbeDescriptor*>(raw);
  if(h->team_size_bitshift()!=4||h->args.dim!=200)throw std::runtime_error("unexpected descriptor team/dimension");
  std::string variant=getenv("SEARCH_VARIANT");void* cache=nullptr;
  if(variant=="cache"||variant=="cache_verify"){
   CK(cudaMalloc(&cache,(size_t)p.gridDim.y*CACHE_ENTRIES*8));size_t nd=0;CK(cudaGraphNodeGetDependencies(node,nullptr,&nd));std::vector<cudaGraphNode_t> deps(nd);CK(cudaGraphNodeGetDependencies(node,deps.data(),&nd));cudaMemsetParams mp{};mp.dst=cache;mp.elementSize=4;mp.width=(size_t)p.gridDim.y*CACHE_ENTRIES*2;mp.height=1;cudaGraphNode_t clear;
   CK(cudaGraphAddMemsetNode(&clear,graph,deps.data(),nd,&mp));CK(cudaGraphAddDependencies(graph,&clear,&node,1));
  }
  ProbeDescriptor* d;CK(cudaMalloc(&d,sizeof(ProbeDescriptor)));CK(cudaMemcpy(d,old,sizeof(ProbeDescriptor),cudaMemcpyDeviceToDevice));rebind_descriptor<<<1,1>>>(d,cache);CK(cudaDeviceSynchronize());owned=d;if(cache)score_allocations.push_back({d,cache});
  void* args[19];for(int i=0;i<19;i++)args[i]=p.kernelParams[i];args[2]=&d;p.kernelParams=args;
  p.func=(void*)cuvs::neighbors::cagra::detail::multi_cta_plain::search_kernel<128,ProbeDescriptor,uint32_t,ProbeFilter>;
  if(variant=="stage"||variant=="traffic")reserve_probe(p.gridDim.x*p.gridDim.y);
  if(variant=="stage")p.func=(void*)cuvs::neighbors::cagra::detail::multi_cta_stage::search_kernel<128,ProbeDescriptor,uint32_t,ProbeFilter>;
  if(variant=="traffic")p.func=(void*)cuvs::neighbors::cagra::detail::multi_cta_traffic::search_kernel<128,ProbeDescriptor,uint32_t,ProbeFilter>;
  if(variant=="cache")p.func=(void*)cuvs::neighbors::cagra::detail::multi_cta_cache::search_kernel<128,ProbeDescriptor,uint32_t,ProbeFilter>;
  if(variant=="cache_verify")p.func=(void*)cuvs::neighbors::cagra::detail::multi_cta_cache_verify::search_kernel<128,ProbeDescriptor,uint32_t,ProbeFilter>;
  cudaFuncAttributes attr;CK(cudaFuncGetAttributes(&attr,p.func));std::cerr<<"probe "<<variant<<" B="<<p.gridDim.y<<" threads="<<p.blockDim.x<<" regs="<<attr.numRegs<<" static_shared="<<attr.sharedSizeBytes<<" dynamic_shared="<<p.sharedMemBytes<<"\n";
  CK(cudaGraphKernelNodeSetParams(node,&p));found++;
 }
 if(found!=1)throw std::runtime_error("expected one search node");return owned;
}
