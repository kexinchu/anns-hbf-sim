#include "ssd_search.hpp"
#include "bc_gate.hpp"
#include <cuda_runtime.h>
#include <fstream>
#include <vector>
#include <chrono>
#include <iostream>
#include <cstdlib>
#include <stdexcept>
#include <sys/resource.h>
int envint(const char*n,int d){return getenv(n)?atoi(getenv(n)):d;}
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(int argc,char**argv){
 if(argc!=9){std::cerr<<"index pqprefix query offset count L batch outprefix\n";return 2;}
 int offset=atoi(argv[4]),count=atoi(argv[5]),L=atoi(argv[6]),B=atoi(argv[7]);std::string out=argv[8];
 uint32_t n,d;std::ifstream qf(argv[3],std::ios::binary);qf.read((char*)&n,4);qf.read((char*)&d,4);
 if(offset<0||count<=0||offset+count>n||B<=0)return 3;
 qf.seekg(8+size_t(offset)*d*4);std::vector<float>queries(size_t(count)*d);qf.read((char*)queries.data(),queries.size()*4);if(!qf)return 4;
 ck(cudaFree(0));ck(cudaDeviceSynchronize());size_t free,total;ck(cudaMemGetInfo(&free,&total));uint64_t context=total-free;
 std::string contextstr=std::to_string(context);setenv("BC_CONTEXT_BYTES",contextstr.c_str(),1);
 gustann::GustANN search(gustann::FLOAT);gustann::GustANNConfig config;
 config.index_file=argv[1];config.pq_file_prefix=argv[2];if(getenv("BC_NAV_PREFIX"))config.nav_graph_prefix=getenv("BC_NAV_PREFIX");
 gustann::HybridExecutorConfig hybrid;hybrid.mini_batch=B;hybrid.thread_cnt=1;hybrid.ctx_per_thread=envint("BC_CONTEXTS",1);hybrid.use_backend=gustann::HybridExecutorConfig::MEMORY;
 search.init_hybrid(config,hybrid);
 std::vector<int>ids(size_t(count)*10),found(count);std::vector<float>dist(size_t(count)*10);
 std::ofstream f(out+".timing.csv");f<<"batch,L,contexts,rep,query_offset,queries,wall_ms,internal_ms,device_bytes_after,context_bytes,minor_faults,major_faults,inblocks\n";
 for(int rep=-envint("BC_WARMUPS",1);rep<envint("BC_REPS",2);rep++){
  gustann::bc_gate_begin_run(rep);ck(cudaDeviceSynchronize());rusage before{},after{};getrusage(RUSAGE_SELF,&before);auto t=std::chrono::steady_clock::now();gustann::GustANNStats stats;
  search.search(queries.data(),count,10,L,ids.data(),dist.data(),found.data(),&stats);ck(cudaDeviceSynchronize());
  getrusage(RUSAGE_SELF,&after);double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();ck(cudaMemGetInfo(&free,&total));
  f<<B<<","<<L<<","<<hybrid.ctx_per_thread<<","<<rep<<","<<offset<<","<<count<<","<<ms<<","<<stats.run_time*1000<<","<<total-free<<","<<context<<","<<(after.ru_minflt-before.ru_minflt)<<","<<(after.ru_majflt-before.ru_majflt)<<","<<(after.ru_inblock-before.ru_inblock)<<"\n";f.flush();
  std::string rp=out+".rep"+std::to_string(rep);std::ofstream o(rp+".ids",std::ios::binary);o.write((char*)ids.data(),ids.size()*sizeof(int));
  std::ofstream od(rp+".dist",std::ios::binary);od.write((char*)dist.data(),dist.size()*sizeof(float));
  std::ofstream of(rp+".found",std::ios::binary);of.write((char*)found.data(),found.size()*sizeof(int));
 }
 std::cout<<"DONE"<<std::endl;
}
