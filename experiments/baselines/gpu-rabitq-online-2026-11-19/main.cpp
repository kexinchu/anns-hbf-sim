#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <optional>
#include <cstdlib>
struct PoolGuard {
 rmm::mr::pool_memory_resource pool{rmm::mr::cuda_memory_resource{},512ull<<20,2ull<<30};
 std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> old;
 PoolGuard(){if(std::getenv("POOL"))old.emplace(rmm::mr::set_current_device_resource(pool));}
 ~PoolGuard(){if(old)rmm::mr::set_current_device_resource(std::move(*old));}
};
#include "audit.hpp"
#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <cuda_runtime.h>
#include <chrono>
#include <fstream>
#include <vector>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
using namespace cuvs::neighbors;
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> std::vector<T> read(std::string p,size_t n,size_t skip=0){std::vector<T> a(n);std::ifstream f(p,std::ios::binary);f.seekg(skip);f.read((char*)a.data(),n*sizeof(T));if(!f)throw std::runtime_error(p);return a;}
int main(int argc,char**argv){try{
 const int n=1000000,raw_d=getenv("HIGH_DIM")?960:96,d=getenv("HIGH_DIM")?1024:128,nq=512,k=10; PoolGuard pool_guard; raft::resources h;
 raft::resource::set_cuda_stream_pool(h,std::make_shared<rmm::cuda_stream_pool>(1));
 auto rawq=read<float>("queries.f32",nq*raw_d);auto gt=read<uint32_t>("truth.u32",nq*k);
 std::vector<float> q(nq*d);for(int i=0;i<nq;i++)std::copy_n(rawq.data()+i*raw_d,raw_d,q.data()+i*d);
 ivf_rabitq::index<int64_t> index(h);
 if(std::filesystem::exists("index.bin")){ivf_rabitq::deserialize(h,"index.bin",&index);}else{
 auto raw=read<float>(getenv("HIGH_DIM")?"base.f32":"/home/kexin/GPU-CPU-ANNS/data/deep10m.fbin",n*raw_d,getenv("HIGH_DIM")?0:8);std::vector<float>x(n*d);
 for(int i=0;i<n;i++)std::copy_n(raw.data()+i*raw_d,raw_d,x.data()+i*d);
 raw.clear();raw.shrink_to_fit();
 ivf_rabitq::index_params p;p.n_lists=1024;p.bits_per_dim=7;p.kmeans_n_iters=20;p.force_streaming=true;p.streaming_batch_size=25000;
 std::cerr<<"BUILD_BEGIN\n";index=ivf_rabitq::build(h,p,raft::make_host_matrix_view<const float,int64_t,raft::row_major>(x.data(),n,d));ck(cudaDeviceSynchronize());ivf_rabitq::serialize(h,"index.bin",index);std::cerr<<"BUILD_DONE_RELOAD_REQUIRED\n";return 0;
 }
 float *dq,*dd;int64_t* di;ck(cudaMalloc(&dq,nq*d*4));ck(cudaMalloc(&dd,nq*k*4));ck(cudaMalloc(&di,nq*k*8));ck(cudaMemcpy(dq,q.data(),nq*d*4,cudaMemcpyHostToDevice));
 stageaudit::init();
 int bs=argc>1?atoi(argv[1]):128,probes=argc>2?atoi(argv[2]):64,reps=argc>3?atoi(argv[3]):5;
 int first=getenv("CALIBRATE")?0:64, count=getenv("CALIBRATE")?64:448;
 if(getenv("LIMIT"))count=atoi(getenv("LIMIT"));
 ivf_rabitq::search_params sp;sp.n_probes=probes;
 if(getenv("MIN_SORT_PAIRS"))sp.min_sort_pairs=atoi(getenv("MIN_SORT_PAIRS"));
 if(getenv("WARMUP"))sp.warmup_clusters=atoi(getenv("WARMUP"));
 std::vector<int64_t> ids(nq*k);std::vector<float> ds(nq*k);
 for(int rep=-1;rep<reps;rep++){
 auto t=std::chrono::steady_clock::now();
 for(int i=first;i<first+count;i+=bs){int b=std::min(bs,first+count-i);
 stageaudit::begin();stageaudit::mark("begin",raft::resource::get_cuda_stream(h).value());
 ivf_rabitq::search(h,sp,index,raft::make_device_matrix_view<const float,int64_t,raft::row_major>(dq+i*d,b,d),raft::make_device_matrix_view<int64_t,int64_t,raft::row_major>(di+i*k,b,k),raft::make_device_matrix_view<float,int64_t,raft::row_major>(dd+i*k,b,k));
 stageaudit::mark("api_return_cleanup",raft::resource::get_cuda_stream(h).value());
 ck(cudaDeviceSynchronize());stageaudit::dump();}
 double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
 ck(cudaMemcpy(ids.data(),di,nq*k*8,cudaMemcpyDeviceToHost));ck(cudaMemcpy(ds.data(),dd,nq*k*4,cudaMemcpyDeviceToHost));int hit=0,bad=0;
 for(int i=first;i<first+count;i++)for(int j=0;j<k;j++){auto id=ids[i*k+j];if(id<0||id>=n)bad++;if(std::find(gt.begin()+i*k,gt.begin()+(i+1)*k,id)!=gt.begin()+(i+1)*k)hit++;}
 std::cout<<"{\"batch\":"<<bs<<",\"probes\":"<<probes<<",\"repeat\":"<<rep<<",\"queries\":"<<count<<",\"ms\":"<<ms<<",\"recall\":"<<double(hit)/(count*k)<<",\"bad_ids\":"<<bad<<"}"<<std::endl;
 if(rep==0){std::string name=getenv("OUT")?getenv("OUT"):"output";std::ofstream f(name+".ids",std::ios::binary);f.write((char*)(ids.data()+first*k),count*k*8);std::ofstream z(name+".dist",std::ios::binary);z.write((char*)(ds.data()+first*k),count*k*4);}
 }
 ck(cudaFree(dq));ck(cudaFree(dd));ck(cudaFree(di));
 }catch(std::exception&e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
