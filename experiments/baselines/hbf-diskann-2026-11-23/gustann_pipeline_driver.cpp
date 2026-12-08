#include "ssd_search.hpp"
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <fstream>
#include <vector>
#include <chrono>
#include <iostream>
int main(int argc,char**argv){
 if(argc!=9){std::cerr<<"index pqprefix query offset count L batch outprefix\n";return 2;}
 int offset=atoi(argv[4]),count=atoi(argv[5]),L=atoi(argv[6]),B=atoi(argv[7]);std::string out=argv[8];
 uint32_t n,d;std::ifstream qf(argv[3],std::ios::binary);qf.read((char*)&n,4);qf.read((char*)&d,4);
 if(offset+count>n||count%B)return 3;
 qf.seekg(8+size_t(offset)*d*4);std::vector<float>queries(size_t(count)*d);qf.read((char*)queries.data(),queries.size()*4);
 gustann::GustANN search(gustann::FLOAT);gustann::GustANNConfig config;
 config.index_file=argv[1];config.pq_file_prefix=argv[2];
 int contexts=getenv("GUSTANN_CONTEXTS")?atoi(getenv("GUSTANN_CONTEXTS")):1;
 if(contexts<1||B%contexts)return 4;
 gustann::HybridExecutorConfig hybrid;hybrid.mini_batch=B/contexts;hybrid.thread_cnt=1;hybrid.ctx_per_thread=contexts;hybrid.use_backend=gustann::HybridExecutorConfig::MEMORY;
 search.init_hybrid(config,hybrid);
 std::vector<int>ids(size_t(count)*10),found(count);std::vector<float>dist(size_t(count)*10);
 std::ofstream f(out+".timing.csv");f<<"batch,L,rep,queries,wall_ms,internal_ms,device_bytes_after\n";
 for(int rep=-1;rep<2;rep++){
  if(getenv("GUSTANN_TRACE"))std::remove(getenv("GUSTANN_TRACE"));
  if(getenv("BANG_PROFILE")&&rep==0)cudaProfilerStart();
  cudaDeviceSynchronize();auto t=std::chrono::steady_clock::now();gustann::GustANNStats stats;
  search.search(queries.data(),count,10,L,ids.data(),dist.data(),found.data(),&stats);cudaDeviceSynchronize();
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();size_t free,total;cudaMemGetInfo(&free,&total);
  f<<B<<","<<L<<","<<rep<<","<<count<<","<<ms<<","<<stats.run_time*1000<<","<<total-free<<"\n";f.flush();
 }
 if(getenv("BANG_PROFILE"))cudaProfilerStop();
 std::ofstream o(out+".ids",std::ios::binary);o.write((char*)ids.data(),ids.size()*sizeof(int));
 std::ofstream od(out+".dist",std::ios::binary);od.write((char*)dist.data(),dist.size()*sizeof(float));
 std::cout<<"DONE"<<std::endl;
}
