#include "bang.h"
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <fstream>
#include <vector>
#include <chrono>
#include <iostream>
int main(int argc,char**argv){
 if(argc!=8){std::cerr<<"prefix query offset count L batch outprefix\n";return 2;}
 int offset=atoi(argv[3]),count=atoi(argv[4]),L=atoi(argv[5]),B=atoi(argv[6]);std::string out=argv[7];
 uint32_t n,d;std::ifstream qf(argv[2],std::ios::binary);qf.read((char*)&n,4);qf.read((char*)&d,4);
 if(offset+count>n||count%B)return 3;
 qf.seekg(8+size_t(offset)*d*4);std::vector<float>queries(size_t(count)*d);qf.read((char*)queries.data(),queries.size()*4);
 BANGSearch<float> search;if(!search.bang_load(argv[1]))return 4;
 search.bang_set_searchparams(10,L,ENUM_DIST_L2);search.bang_alloc(B);
 size_t free,total;cudaMemGetInfo(&free,&total);std::cout<<"ALLOC_DEVICE_BYTES "<<total-free<<std::endl;
 std::vector<result_ann_t>ids(size_t(count)*10);std::vector<float>dist(size_t(count)*10);
 std::ofstream f(out+".timing.csv");f<<"batch,L,rep,offset,ms\n";
 for(int rep=-1;rep<2;rep++)for(int begin=0;begin<(rep<0?B:count);begin+=B){
  if(getenv("BANG_PROFILE")&&rep==0&&begin==0)cudaProfilerStart();
  cudaDeviceSynchronize();auto t=std::chrono::steady_clock::now();
  search.bang_init(B);search.bang_query(queries.data()+size_t(begin)*d,B,ids.data()+begin*10,dist.data()+begin*10);cudaDeviceSynchronize();
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
  f<<B<<","<<L<<","<<rep<<","<<begin<<","<<ms<<"\n";f.flush();
 }
 if(getenv("BANG_PROFILE"))cudaProfilerStop();
 std::ofstream o(out+".ids",std::ios::binary);o.write((char*)ids.data(),ids.size()*sizeof(result_ann_t));
 search.bang_free();search.bang_unload();std::cout<<"DONE"<<std::endl;
}
