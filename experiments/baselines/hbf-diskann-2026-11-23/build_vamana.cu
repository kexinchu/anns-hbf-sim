#include <cuvs/neighbors/vamana.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/host_mdspan.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <iostream>
#include <chrono>
int main(int argc,char**argv) {
  if(argc!=3) return 2;
  int fd=open(argv[1],O_RDONLY); if(fd<0)return 3;
  struct stat st;fstat(fd,&st);
  auto p=(char*)mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
  if(p==MAP_FAILED)return 4;
  uint32_t n=((uint32_t*)p)[0], d=((uint32_t*)p)[1];
  std::cout<<"N="<<n<<" D="<<d<<std::endl;
  raft::resources res;
  cuvs::neighbors::vamana::index_params params;
  params.graph_degree=64; params.visited_size=128; params.queue_size=255;
  params.vamana_iters=2; params.max_fraction=0.005; params.reverse_batchsize=100000;
  if(getenv("VAMANA_DEFAULT_BATCH")){params.max_fraction=0.06;params.reverse_batchsize=1000000;}
  std::cout<<"max_fraction="<<params.max_fraction<<" reverse_batchsize="<<params.reverse_batchsize<<std::endl;
  auto t=std::chrono::steady_clock::now();
  float* device_data=nullptr;
  if(cudaMalloc(&device_data,size_t(n)*d*sizeof(float))!=cudaSuccess)return 5;
  if(cudaMemcpy(device_data,p+8,size_t(n)*d*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess)return 6;
  auto view=raft::make_device_matrix_view<const float,int64_t>(device_data,n,d);
  auto index=cuvs::neighbors::vamana::build(res,params,view);
  std::cout<<"BUILD_SECONDS "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()<<std::endl;
  cuvs::neighbors::vamana::serialize(res,argv[2],index,false,false);
  std::cout<<"SAVED "<<argv[2]<<" medoid="<<index.medoid()<<std::endl;
  cudaFree(device_data);munmap(p,st.st_size);close(fd);
}
