#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <fstream>
#include <cuda_profiler_api.h>
#include <cstdlib>
#include <iostream>
#include <chrono>
#include <filesystem>
#include <algorithm>
namespace rq=cuvs::neighbors::ivf_rabitq;
__global__ void refine32(const float* x,const float* q,const int64_t* ids,int64_t* out){
 int t=threadIdx.x,b=blockIdx.x;float v=0;for(int j=0;j<200;j++)v=fmaf(x[(b*32+t)*200+j],q[b*201+j],v);v=-v;int64_t id=ids[b*32+t];
 for(int k=0;k<10;k++){float a=v;int64_t ix=id;for(int s=16;s;s/=2){float z=__shfl_down_sync(0xffffffff,a,s);int64_t zi=__shfl_down_sync(0xffffffff,ix,s);if(t+s<32&&(z<a||(z==a&&zi<ix))){a=z;ix=zi;}}int64_t best=__shfl_sync(0xffffffff,ix,0);if(t==0)out[b*10+k]=best;if(id==best)v=INFINITY;}
}
std::vector<float> readbin(std::string p,int& n,int& d){std::ifstream f(p,std::ios::binary);f.read((char*)&n,4);f.read((char*)&d,4);if(!f||n<=0||d<=0)throw std::runtime_error("bad input");std::vector<float>x(size_t(n)*d);f.read((char*)x.data(),x.size()*4);if(!f)throw std::runtime_error("short input");return x;}
int main(int argc,char**argv){try{
 if(argc<3)throw std::runtime_error("usage: build|validation|test bits [mode probe batch]");
 std::string phase=argv[1];int bits=std::stoi(argv[2]);bool building=phase=="build";bool refine=phase.find("32")!=std::string::npos;std::string split=phase.substr(0,phase.find("32"));int width=refine?32:10;
 cudaFree(nullptr);size_t initial,total;cudaMemGetInfo(&initial,&total);
 rmm::mr::cuda_memory_resource upstream;
 size_t limit=building?32ULL*1024*1024*1024:2ULL*1024*1024*1024-64ULL*1024*1024;
 rmm::mr::limiting_resource_adaptor<rmm::mr::cuda_memory_resource> limited(&upstream,limit);
 rmm::mr::pool_memory_resource<decltype(limited)> pool(&limited,limit,limit);
 rmm::mr::statistics_resource_adaptor<decltype(pool)> stats(&pool);
 auto old=rmm::mr::set_current_device_resource(&stats);
 {
 raft::device_resources h;
 raft::resource::set_workspace_resource(h,std::shared_ptr<rmm::mr::device_memory_resource>(&stats,[](auto*){}),limit);
 auto stream=raft::resource::get_cuda_stream(h);std::string indexfile="index_b"+std::to_string(bits)+".bin";
 if(building){
  int n,d;auto x=readbin("inputs/base_lift.fbin",n,d);rq::index_params p;p.n_lists=4096;p.bits_per_dim=bits;p.kmeans_n_iters=20;p.max_train_points_per_cluster=256;
  auto t=std::chrono::steady_clock::now();auto idx=rq::build(h,p,raft::make_host_matrix_view<const float,int64_t>(x.data(),n,d));raft::resource::sync_stream(h);
  rq::serialize(h,indexfile,idx);std::cout<<"BUILD_DONE,"<<bits<<","<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()<<","<<stats.get_bytes_counter().peak<<std::endl;
 }else{
  rq::index<int64_t> idx(h);rq::deserialize(h,indexfile,&idx);int n,d;auto q=readbin("inputs/"+split+".fbin",n,d);int rn,rd;std::vector<float> raw;if(refine)raw=readbin("/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin",rn,rd);
  std::filesystem::create_directories(phase+"_b"+std::to_string(bits));
  std::vector<int> modes=split=="validation"?std::vector<int>{0,2,3}:std::vector<int>{std::stoi(argv[3])};
  std::vector<int> probes=split=="validation"?std::vector<int>{64,128,256,512,1024}:std::vector<int>{std::stoi(argv[4])};
  std::vector<int> batches=split=="validation"?std::vector<int>{128}:std::vector<int>{std::stoi(argv[5])};
  for(int B:batches)for(int m:modes)for(int np:probes){
   try {
   auto dq=raft::make_device_matrix<float,int64_t>(h,B,d);auto di=raft::make_device_matrix<int64_t,int64_t>(h,B,width);auto dd=raft::make_device_matrix<float,int64_t>(h,B,width);
   auto dx=raft::make_device_matrix<float,int64_t>(h,refine?B*32:0,200);auto final=raft::make_device_matrix<int64_t,int64_t>(h,B,10);std::vector<float> hx(refine?size_t(B)*32*200:0);std::vector<int64_t> candidate(size_t(B)*width);
   rq::search_params sp;sp.mode=static_cast<rq::search_mode>(m);sp.n_probes=np;
   std::string stem=phase+"_b"+std::to_string(bits)+"/m"+std::to_string(m)+"_p"+std::to_string(np)+"_B"+std::to_string(B);
   std::ofstream times(stem+".csv");times<<"repeat,lo,wall_us,device_us\n";std::vector<int64_t> ids(size_t(n)*10),all_candidates(size_t(n)*width);
   cudaEvent_t begin,end;cudaEventCreate(&begin);cudaEventCreate(&end);
   for(int rep=0;rep<4;rep++)for(int lo=0;lo<n;lo+=B){
    if(getenv("PROFILE")&&rep==1&&lo==0)cudaProfilerStart();
    auto t=std::chrono::steady_clock::now();cudaMemcpyAsync(dq.data_handle(),q.data()+size_t(lo)*d,size_t(B)*d*4,cudaMemcpyHostToDevice,stream);
    cudaEventRecord(begin,stream);auto qv=raft::make_device_matrix_view<const float,int64_t>(dq.data_handle(),B,d);
    rq::search(h,sp,idx,qv,di.view(),dd.view());cudaEventRecord(end,stream);
    cudaMemcpyAsync(candidate.data(),di.data_handle(),size_t(B)*width*8,cudaMemcpyDeviceToHost,stream);raft::resource::sync_stream(h);
    if(refine){for(size_t z=0;z<candidate.size();z++){if(candidate[z]<0||candidate[z]>=rn)throw std::runtime_error("bad candidate");std::copy_n(raw.data()+candidate[z]*200,200,hx.data()+z*200);}cudaMemcpyAsync(dx.data_handle(),hx.data(),hx.size()*4,cudaMemcpyHostToDevice,stream);refine32<<<B,32,0,stream>>>(dx.data_handle(),dq.data_handle(),di.data_handle(),final.data_handle());cudaMemcpyAsync(ids.data()+size_t(lo)*10,final.data_handle(),size_t(B)*10*8,cudaMemcpyDeviceToHost,stream);raft::resource::sync_stream(h);}else{std::copy(candidate.begin(),candidate.end(),ids.begin()+size_t(lo)*10);}
    auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();float ms;cudaEventElapsedTime(&ms,begin,end);
    if(refine&&rep==0&&lo==0){for(int b=0;b<B;b++){std::vector<std::pair<float,int64_t>> expected;for(int k=0;k<32;k++){float v=0;for(int j=0;j<200;j++)v=std::fma(hx[(b*32+k)*200+j],q[b*201+j],v);expected.emplace_back(-v,candidate[b*32+k]);}std::sort(expected.begin(),expected.end());for(int k=0;k<10;k++)if(expected[k].second!=ids[b*10+k])throw std::runtime_error("refine CPU FMA check failed");}}
    if(rep==3)std::copy(candidate.begin(),candidate.end(),all_candidates.begin()+size_t(lo)*width);
    if(getenv("PROFILE")&&rep==1&&lo+B==2048)cudaProfilerStop();
    if(rep)times<<rep<<","<<lo<<","<<us<<","<<ms*1000<<"\n";
   }
   cudaEventDestroy(begin);cudaEventDestroy(end);std::ofstream f(stem+".i64",std::ios::binary);f.write((char*)ids.data(),ids.size()*8);
   std::ofstream fc(stem+".candidates.i64",std::ios::binary);fc.write((char*)all_candidates.data(),all_candidates.size()*8);
   size_t freeb;cudaMemGetInfo(&freeb,&total);std::cout<<"SEARCH_DONE,"<<stem<<","<<stats.get_bytes_counter().peak<<","<<initial-freeb<<std::endl;
   }catch(std::bad_alloc const&e){std::cerr<<"CONFIG_OOM,"<<m<<","<<np<<","<<e.what()<<std::endl;}
  }
 }
 }
 rmm::mr::set_current_device_resource(old);return 0;
 }catch(std::exception const&e){std::cerr<<"FAIL "<<e.what()<<std::endl;return 2;}}
