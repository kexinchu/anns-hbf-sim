#include <cuvs/neighbors/cagra.hpp>
#include "mixed_resource.hpp"
#include <trace_capture.cuh>
#include <filesystem>
static budget_vmm::Resource* mapped_resource = nullptr;
static size_t actual_grain=0;
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <fstream>
#include <iostream>
#include <vector>
#include <set>
#include <cmath>
#include <cstring>
#include <unistd.h>
void ck(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
template<class T,class I=int64_t> auto load(raft::resources const& res,std::string path, bool mixed=false){
 std::ifstream f(path,std::ios::binary);uint64_t h[3];f.read((char*)h,24);
 if(!f||h[0]==0||h[1]==0||h[2]!=sizeof(T)||h[0]>65536||h[1]>4096)throw std::runtime_error("tiny matrix shape/type gate");
 std::vector<T> bytes(h[0]*h[1]);f.read((char*)bytes.data(),bytes.size()*sizeof(T));if(!f||f.peek()!=EOF)throw std::runtime_error("matrix payload length gate");
 if(mixed){std::vector<bool> placement((bytes.size()*sizeof(T)+actual_grain-1)/actual_grain,false);placement[0]=true;mapped_resource->arm_next(bytes.size()*sizeof(T),placement,path);}
 auto a=raft::make_device_matrix<T,I>(res,static_cast<I>(h[0]),static_cast<I>(h[1]));ck(cudaMemcpy(a.data_handle(),bytes.data(),bytes.size()*sizeof(T),cudaMemcpyHostToDevice));
 if(mixed)mapped_resource->assert_consumed();
 std::vector<T> back(bytes.size());ck(cudaMemcpy(back.data(),a.data_handle(),back.size()*sizeof(T),cudaMemcpyDeviceToHost));
 if(memcmp(bytes.data(),back.data(),bytes.size()*sizeof(T)))throw std::runtime_error("matrix roundtrip mismatch");return a;
}
int main(int argc,char**argv){try{
 if(argc!=6||std::string(argv[5])!="authorized_trace")throw std::runtime_error("graphdir pqdir queryfbin fresh_outdir authorized_trace");
 if(!std::filesystem::create_directory(argv[4]))throw std::runtime_error("fresh output directory required");
 char host[256];gethostname(host,sizeof(host));if(std::string(host).find("cloudsys01")!=0)throw std::runtime_error("remote only");
 ck(cudaFree(nullptr));CUdevice dev;budget_vmm::check(cuDeviceGet(&dev,0),"cuDeviceGet");CUmemAllocationProp dp{},hp{};dp.type=hp.type=CU_MEM_ALLOCATION_TYPE_PINNED;dp.location={CU_MEM_LOCATION_TYPE_DEVICE,dev};hp.location={CU_MEM_LOCATION_TYPE_HOST_NUMA,0};size_t dg=0,hg=0;budget_vmm::check(cuMemGetAllocationGranularity(&dg,&dp,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"device grain");budget_vmm::check(cuMemGetAllocationGranularity(&hg,&hp,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"host grain");actual_grain=std::lcm(dg,hg);budget_vmm::Resource resource(dev,0);mapped_resource=&resource;rmm::mr::statistics_resource_adaptor stats(resource);auto old=rmm::mr::set_current_device_resource(stats);
 {
 raft::resources res;auto graph=load<uint32_t>(res,std::string(argv[1])+"/graph.matrix",true);auto vq=load<half,uint32_t>(res,std::string(argv[2])+"/vq.matrix");auto pq=load<half,uint32_t>(res,std::string(argv[2])+"/pq.matrix");auto codes=load<uint8_t>(res,std::string(argv[2])+"/codes.matrix",true);
 cuvs::neighbors::device_vpq_dataset<half,int64_t> owner(std::move(vq),std::move(pq),std::move(codes));
 cuvs::neighbors::cagra::device_pq_index<float,uint32_t,half> index(res,cuvs::distance::DistanceType::L2Expanded,owner.as_dataset_view(),raft::make_const_mdspan(graph.view()));
 std::ifstream qfile(argv[3],std::ios::binary);uint32_t h[2];qfile.read((char*)h,8);if(h[0]<8||h[1]!=512)throw std::runtime_error("query shape");std::vector<float> qhost(8*512);qfile.read((char*)qhost.data(),qhost.size()*4);if(!qfile)throw std::runtime_error("query truncated");
 auto q=raft::make_device_matrix<float,int64_t>(res,8,512);ck(cudaMemcpy(q.data_handle(),qhost.data(),qhost.size()*4,cudaMemcpyHostToDevice));auto ids=raft::make_device_matrix<uint32_t,int64_t>(res,8,1024);auto dd=raft::make_device_matrix<float,int64_t>(res,8,1024);
 cuvs::neighbors::cagra::search_params params;params.algo=cuvs::neighbors::cagra::search_algo::MULTI_CTA;params.itopk_size=1024;params.search_width=1;
 using TraceState=cuvs::neighbors::cagra::detail::hbf_trace_state;
 using TraceEvent=cuvs::neighbors::cagra::detail::hbf_trace_event;
 const size_t capacity=1ULL<<20,hostbytes=capacity*sizeof(TraceEvent);
 resource.reserve_external_host(hostbytes);TraceEvent*host_events=nullptr;void*device_events=nullptr;
 ck(cudaHostAlloc((void**)&host_events,hostbytes,cudaHostAllocMapped));ck(cudaHostGetDevicePointer(&device_events,host_events,0));
 auto trace_state=raft::make_device_matrix<TraceState,int64_t>(res,1,1);
 TraceState state{(TraceEvent*)device_events,capacity,0,0,0};
 ck(cudaMemcpy(trace_state.data_handle(),&state,sizeof(state),cudaMemcpyHostToDevice));
 params.hbf_trace_state=trace_state.data_handle();params.hbf_trace_query_base=0;
 cuvs::neighbors::cagra::search(res,params,index,raft::make_const_mdspan(q.view()),ids.view(),dd.view());ck(cudaDeviceSynchronize());
 ck(cudaMemcpy(&state,trace_state.data_handle(),sizeof(state),cudaMemcpyDeviceToHost));
 if(state.overflow||state.count>capacity)throw std::runtime_error("trace overflow: reject output");
 size_t graph_events=0,code_events=0;std::set<uint32_t> traced_queries;
 for(size_t i=0;i<state.count;++i){const auto&e=host_events[i];if(e.query>=8||e.node>=graph.extent(0)||(e.type!=1&&e.type!=2))throw std::runtime_error("invalid trace event");traced_queries.insert(e.query);if(e.type==1){graph_events++;if(!e.round)throw std::runtime_error("invalid parent round");}else code_events++;}
 if(!graph_events||!code_events||traced_queries.size()!=8)throw std::runtime_error("trace coverage missing");
 std::ofstream trace(std::string(argv[4])+"/events.bin",std::ios::binary);trace.write((char*)host_events,state.count*sizeof(TraceEvent));trace.close();

 ck(cudaFreeHost(host_events));resource.release_external_host(hostbytes);
 std::vector<uint32_t> hi(8*1024);std::vector<float> hd(8*1024);ck(cudaMemcpy(hi.data(),ids.data_handle(),hi.size()*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(hd.data(),dd.data_handle(),hd.size()*4,cudaMemcpyDeviceToHost));
 std::ofstream idsfile(std::string(argv[4])+"/ids.u32",std::ios::binary);idsfile.write((char*)hi.data(),hi.size()*4);idsfile.close();
 std::ofstream distfile(std::string(argv[4])+"/dist.f32",std::ios::binary);distfile.write((char*)hd.data(),hd.size()*4);distfile.close();
 int minvalid=1024;for(int qi=0;qi<8;qi++){std::set<uint32_t> seen;for(int j=0;j<1024;j++){auto id=hi[qi*1024+j];auto d=hd[qi*1024+j];if(id==UINT32_MAX&&d==std::numeric_limits<float>::max())continue;if(id>=graph.extent(0)||!std::isfinite(d)||!seen.insert(id).second)throw std::runtime_error("search invalid IDs/scores/duplicates");}minvalid=std::min(minvalid,(int)seen.size());}if(minvalid<512)throw std::runtime_error("insufficient valid candidates");
 std::ofstream info(std::string(argv[4])+"/trace.json");info<<"{\"complete\":true,\"events\":"<<state.count<<",\"event_bytes\":"<<sizeof(TraceEvent)<<",\"graph_events\":"<<graph_events<<",\"code_events\":"<<code_events<<",\"overflow\":false,\"query_rows\":[0,8],\"pinned_trace_bytes\":"<<hostbytes<<",\"scope\":\"instrumented support only; not HBF-ready timestamps or timing\"}\n";
 std::cout<<"{\"complete\":true,\"all_matrix_byte_roundtrips\":true,\"query_rows\":[0,8],\"min_valid_candidates\":"<<minvalid<<",\"shared_device_ledger_peak_bytes\":"<<resource.peak_device()<<",\"shared_device_current_bytes\":"<<resource.usage().device_bytes<<",\"shared_host_current_bytes\":"<<resource.usage().host_bytes<<",\"actual_vmm_granularity\":"<<actual_grain<<",\"scope\":\"VMM mixed host/device public-owner reconstruction and search support only; no full-corpus quality claim\"}\n";
 }
 rmm::mr::set_current_device_resource(old);return 0;
 }catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 2;}}
