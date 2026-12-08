// Native author IVF-RaBitQ raw-squared-L2, resident-only deployment baseline.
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
#include <algorithm>
namespace rq=cuvs::neighbors::ivf_rabitq;
std::vector<float> readbin(std::string p,int& n,int& d){std::ifstream f(p,std::ios::binary);f.read((char*)&n,4);f.read((char*)&d,4);if(!f||n<=0||d!=512)throw std::runtime_error("expected LAION dim512");std::vector<float>x(size_t(n)*d);f.read((char*)x.data(),x.size()*4);if(!f)throw std::runtime_error("short input");return x;}
int main(int argc,char**argv){try{
 if(argc<3)throw std::runtime_error("usage: build|validation|test bits [mode probe batch]");
 std::string phase=argv[1];int bits=std::stoi(argv[2]);bool building=phase=="build";if(!building&&phase!="validation"&&phase!="test")throw std::runtime_error("invalid phase");
 cudaFree(nullptr);size_t initial,total;cudaMemGetInfo(&initial,&total);
 rmm::mr::cuda_memory_resource upstream;size_t limit=(building?44ULL:8ULL)*1024*1024*1024-(building?0:64ULL*1024*1024);
 rmm::mr::limiting_resource_adaptor<rmm::mr::cuda_memory_resource> limited(&upstream,limit);
 rmm::mr::statistics_resource_adaptor<decltype(limited)> stats(&limited);auto old=rmm::mr::set_current_device_resource(&stats);
 {
 raft::device_resources h;raft::resource::set_workspace_resource(h,std::shared_ptr<rmm::mr::device_memory_resource>(&stats,[](auto*){}),limit);
 auto stream=raft::resource::get_cuda_stream(h);std::string indexfile="index_b"+std::to_string(bits)+".bin";
 if(building){
  if(std::filesystem::exists(indexfile))throw std::runtime_error("refusing overwrite index");int n,d;auto x=readbin("/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin",n,d);
  rq::index_params p;p.metric=cuvs::distance::DistanceType::L2Expanded;p.n_lists=4096;p.bits_per_dim=bits;p.kmeans_n_iters=20;p.max_train_points_per_cluster=256;
  auto t=std::chrono::steady_clock::now();auto idx=rq::build(h,p,raft::make_host_matrix_view<const float,int64_t>(x.data(),n,d));raft::resource::sync_stream(h);
  rq::serialize(h,indexfile,idx);std::cout<<"BUILD_DONE,"<<bits<<","<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()<<","<<stats.get_bytes_counter().peak<<std::endl;
 }else{
  rq::index<int64_t> idx(h);rq::deserialize(h,indexfile,&idx);int n,d;auto q=readbin("inputs/"+phase+".fbin",n,d);std::filesystem::create_directories(phase+"_b"+std::to_string(bits));
  std::vector<int> modes=phase=="validation"&&argc<6?std::vector<int>{0,2,3}:std::vector<int>{std::stoi(argv[3])};
  std::vector<int> probes=phase=="validation"&&argc<6?std::vector<int>{512,1024,2048}:std::vector<int>{std::stoi(argv[4])};
  std::vector<int> batches=phase=="validation"&&argc<6?std::vector<int>{128}:std::vector<int>{std::stoi(argv[5])};
  for(int B:batches)for(int m:modes)for(int np:probes){try{
   if(n%B)throw std::runtime_error("batch must divide split");auto dq=raft::make_device_matrix<float,int64_t>(h,B,d);auto di=raft::make_device_matrix<int64_t,int64_t>(h,B,10);auto dd=raft::make_device_matrix<float,int64_t>(h,B,10);
   rq::search_params sp;sp.mode=static_cast<rq::search_mode>(m);sp.n_probes=np;
   std::string stem=phase+"_b"+std::to_string(bits)+"/m"+std::to_string(m)+"_p"+std::to_string(np)+"_B"+std::to_string(B);
   if(std::filesystem::exists(stem+".csv"))throw std::runtime_error("refusing overwrite search");std::ofstream times(stem+".csv");times<<"repeat,lo,wall_us,stream_elapsed_us\n";std::vector<int64_t> ids(size_t(n)*10);
   cudaEvent_t begin,end;cudaEventCreate(&begin);cudaEventCreate(&end);
   // Entire first split pass warms the exact native kernel/configuration.
   for(int rep=0;rep<3;rep++)for(int lo=0;lo<n;lo+=B){
    auto t=std::chrono::steady_clock::now();cudaMemcpyAsync(dq.data_handle(),q.data()+size_t(lo)*d,size_t(B)*d*4,cudaMemcpyHostToDevice,stream);
    cudaEventRecord(begin,stream);auto qv=raft::make_device_matrix_view<const float,int64_t>(dq.data_handle(),B,d);rq::search(h,sp,idx,qv,di.view(),dd.view());cudaEventRecord(end,stream);
    cudaMemcpyAsync(ids.data()+size_t(lo)*10,di.data_handle(),size_t(B)*10*8,cudaMemcpyDeviceToHost,stream);raft::resource::sync_stream(h);
    auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();float ms;cudaEventElapsedTime(&ms,begin,end);if(rep)times<<rep<<","<<lo<<","<<us<<","<<ms*1000<<"\n";
   }
   cudaEventDestroy(begin);cudaEventDestroy(end);std::ofstream f(stem+".i64",std::ios::binary);f.write((char*)ids.data(),ids.size()*8);size_t freeb;cudaMemGetInfo(&freeb,&total);
   std::cout<<"SEARCH_DONE,"<<stem<<","<<stats.get_bytes_counter().peak<<","<<initial-freeb<<std::endl;
  }catch(std::bad_alloc const&e){std::cerr<<"CONFIG_OOM,"<<m<<","<<np<<","<<e.what()<<std::endl;}}
 }
 }
 rmm::mr::set_current_device_resource(old);std::ifstream maps("/proc/self/maps");std::string line;while(std::getline(maps,line)){if((line.find("libcu")!=std::string::npos||line.find("libnv")!=std::string::npos)&&line.find("/")!=std::string::npos)std::cout<<"CUDA_MAP,"<<line.substr(line.find("/"))<<std::endl;}return 0;
 }catch(std::exception const&e){std::cerr<<"FAIL "<<e.what()<<std::endl;return 2;}}
