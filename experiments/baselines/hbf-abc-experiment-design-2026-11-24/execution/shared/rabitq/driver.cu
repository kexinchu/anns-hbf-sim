// Native resident IVF-RaBitQ baseline. No simulated or real external reads.
#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <fstream>
#include <iostream>
#include <chrono>
#include <filesystem>
#include <vector>
namespace rq=cuvs::neighbors::ivf_rabitq;
std::vector<float> input(std::string p,int& n,int& d){
 std::ifstream f(p,std::ios::binary);f.read((char*)&n,4);f.read((char*)&d,4);
 if(!f||n<=0||d!=512)throw std::runtime_error("invalid query file");
 std::vector<float>x(size_t(n)*d);f.read((char*)x.data(),x.size()*4);
 if(!f)throw std::runtime_error("short input");return x;
}
int main(int argc,char**argv){try{
 if(argc!=8)throw std::runtime_error("index queries training out mode probes repeats");
 const int B=32;std::string out=argv[4];
 if(std::filesystem::exists(out))throw std::runtime_error("refusing overwrite");
 std::filesystem::create_directories(out);
 cudaFree(nullptr);size_t free0,total;cudaMemGetInfo(&free0,&total);
 rmm::mr::cuda_memory_resource up;
 size_t cap=8ULL*1024*1024*1024-64ULL*1024*1024;
 rmm::mr::limiting_resource_adaptor<decltype(up)> limit(&up,cap);
 rmm::mr::statistics_resource_adaptor<decltype(limit)> stats(&limit);
 auto previous=rmm::mr::set_current_device_resource(&stats);
 {
  raft::device_resources h;
  raft::resource::set_workspace_resource(h,std::shared_ptr<rmm::mr::device_memory_resource>(&stats,[](auto*){}),cap);
  auto stream=raft::resource::get_cuda_stream(h);
  rq::index<int64_t> idx(h);rq::deserialize(h,argv[1],&idx);
  int n,d,nt,dt;auto q=input(argv[2],n,d);auto train=input(argv[3],nt,dt);
  if(n%B||nt<B)throw std::runtime_error("invalid batch/split");
  auto dq=raft::make_device_matrix<float,int64_t>(h,B,d);
  auto di=raft::make_device_matrix<int64_t,int64_t>(h,B,10);
  auto dd=raft::make_device_matrix<float,int64_t>(h,B,10);
  auto qv=raft::make_device_matrix_view<const float,int64_t>(dq.data_handle(),B,d);
  rq::search_params sp;sp.mode=static_cast<rq::search_mode>(std::stoi(argv[5]));sp.n_probes=std::stoi(argv[6]);
  for(int w=0;w<3;w++){
   cudaMemcpyAsync(dq.data_handle(),train.data(),size_t(B)*d*4,cudaMemcpyHostToDevice,stream);
   rq::search(h,sp,idx,qv,di.view(),dd.view());raft::resource::sync_stream(h);
  }
  cudaEvent_t b,e;cudaEventCreate(&b);cudaEventCreate(&e);
  std::ofstream times(out+"/timeline.csv");times<<"rep,query_offset,wall_us,gpu_event_us\n";
  std::vector<int64_t> ids(size_t(n)*10);std::vector<float> dist(size_t(n)*10);
  for(int rep=0;rep<std::stoi(argv[7]);rep++){
   for(int lo=0;lo<n;lo+=B){
    auto t=std::chrono::steady_clock::now();
    cudaMemcpyAsync(dq.data_handle(),q.data()+size_t(lo)*d,size_t(B)*d*4,cudaMemcpyHostToDevice,stream);
    cudaEventRecord(b,stream);rq::search(h,sp,idx,qv,di.view(),dd.view());cudaEventRecord(e,stream);
    cudaMemcpyAsync(ids.data()+size_t(lo)*10,di.data_handle(),size_t(B)*10*8,cudaMemcpyDeviceToHost,stream);
    cudaMemcpyAsync(dist.data()+size_t(lo)*10,dd.data_handle(),size_t(B)*10*4,cudaMemcpyDeviceToHost,stream);
    raft::resource::sync_stream(h);float ms;cudaEventElapsedTime(&ms,b,e);
    double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
    times<<rep<<","<<lo<<","<<us<<","<<ms*1000<<"\n";
   }
   std::ofstream f(out+"/rep"+std::to_string(rep)+".i64",std::ios::binary);f.write((char*)ids.data(),ids.size()*8);
   std::ofstream g(out+"/rep"+std::to_string(rep)+".f32",std::ios::binary);g.write((char*)dist.data(),dist.size()*4);
  }
  cudaEventDestroy(b);cudaEventDestroy(e);size_t free1;cudaMemGetInfo(&free1,&total);
  std::cout<<"SEARCH_DONE,"<<n<<","<<B<<","<<stats.get_bytes_counter().peak<<","<<free0-free1<<std::endl;
 }
 rmm::mr::set_current_device_resource(previous);
 return 0;
}catch(std::exception const&e){std::cerr<<"FAIL,"<<e.what()<<std::endl;return 2;}}
