// Native cuVS26.10 offline host-input bridge. Prepared; caller owns GPU guard.
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

void ck(cudaError_t status) { if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
template<class T> void export_matrix(std::string path,T const* ptr,uint64_t rows,uint64_t cols){
 if(std::filesystem::exists(path)) throw std::runtime_error("refuse overwrite");
 std::ofstream f(path+".partial",std::ios::binary);if(!f)throw std::runtime_error("open output failed");
 uint64_t header[3]={rows,cols,sizeof(T)};f.write((char*)header,sizeof(header));
 uint64_t bytes=rows*cols*sizeof(T),offset=0;std::vector<char> staging(64ULL<<20);
 while(offset<bytes){auto count=std::min<uint64_t>(bytes-offset,staging.size());ck(cudaMemcpy(staging.data(),(char const*)ptr+offset,count,cudaMemcpyDeviceToHost));f.write(staging.data(),count);offset+=count;}
 f.flush();if(!f)throw std::runtime_error("short output");f.close();std::filesystem::rename(path+".partial",path);
}
int main(int argc,char** argv){
 try{
  if(argc!=9)throw std::runtime_error("usage: phase[dryrun|graph|pq] fp16_fbin outdir rows degree pq_dim vq_centers authorized_offline");
  std::string phase=argv[1],base=argv[2],out=argv[3];int64_t n=std::stoll(argv[4]);uint32_t degree=std::stoul(argv[5]),pq=std::stoul(argv[6]),vq=std::stoul(argv[7]);
  if(std::string(argv[8])!="authorized_offline"||n<=0||(degree!=32&&degree!=64)||(pq!=64&&pq!=128))throw std::runtime_error("invalid explicit offline config");
  char host[256];gethostname(host,sizeof(host));if(std::string(host).find("cloudsys01")!=0)throw std::runtime_error("remote cloudsys01 only");
  int fd=open(base.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("base open failed");struct stat statbuf{};fstat(fd,&statbuf);
  uint32_t header[2];if(read(fd,header,8)!=8||header[1]!=512||n>header[0]||statbuf.st_size!=int64_t(header[0])*512*2+8)throw std::runtime_error("FP16 base shape/file-size mismatch");
  if(phase=="dryrun"){std::cout<<"{\"rows\":"<<n<<",\"dim\":512,\"raw_fp16_bytes\":"<<n*512*2<<",\"graph_bytes\":"<<n*degree*4<<",\"pq_min_encoded_bytes\":"<<n*(pq+4)<<",\"offline_cap_bytes\":"<<(44ULL<<30)<<",\"gpu_initialized\":false,\"scope\":\"footprint only, excludes workspace\"}\n";close(fd);return 0;}
  if(phase!="graph"&&phase!="pq")throw std::runtime_error("invalid phase");
  if(!std::filesystem::create_directory(out))throw std::runtime_error("output directory must be fresh");
  void* map=mmap(nullptr,statbuf.st_size,PROT_READ,MAP_PRIVATE,fd,0);if(map==MAP_FAILED)throw std::runtime_error("mmap failed");
  auto raw=reinterpret_cast<half*>(static_cast<char*>(map)+8);
  ck(cudaFree(nullptr));size_t initialfree,total;ck(cudaMemGetInfo(&initialfree,&total));
  rmm::mr::limiting_resource_adaptor limited(rmm::mr::cuda_memory_resource{},44ULL<<30);
  rmm::mr::statistics_resource_adaptor stats(limited);auto previous=rmm::mr::set_current_device_resource(stats);
  {
   raft::resources res;auto hostview=raft::make_host_matrix_view<half,int64_t>(raw,n,512);
   if(phase=="graph"){
    cuvs::neighbors::cagra::index_params params;params.graph_degree=degree;params.intermediate_graph_degree=std::max(64U,2*degree);params.attach_dataset_on_build=false;
    params.graph_build_params=cuvs::neighbors::cagra::graph_build_params::nn_descent_params(params.intermediate_graph_degree);
    auto data=cuvs::neighbors::make_host_standard_dataset_view(hostview);
    auto index=cuvs::neighbors::cagra::build(res,params,data);ck(cudaDeviceSynchronize());
    auto graph=index.graph();export_matrix(out+"/graph.matrix",graph.data_handle(),graph.extent(0),graph.extent(1));
    cuvs::neighbors::cagra::serialize(res,out+"/graph.cagra",index,false);
   }else{
    cuvs::neighbors::vpq_params params;params.pq_bits=8;params.pq_dim=pq;params.vq_n_centers=vq;params.kmeans_n_iters=25;
    auto data=cuvs::preprocessing::quantize::pq::make_vpq_dataset(res,params,hostview);ck(cudaDeviceSynchronize());
    export_matrix(out+"/vq.matrix",data.vq_code_book.data_handle(),data.vq_code_book.extent(0),data.vq_code_book.extent(1));
    export_matrix(out+"/pq.matrix",data.pq_code_book.data_handle(),data.pq_code_book.extent(0),data.pq_code_book.extent(1));
    export_matrix(out+"/codes.matrix",data.data.data_handle(),data.data.extent(0),data.data.extent(1));
   }
   ck(cudaDeviceSynchronize());auto counter=stats.get_bytes_counter();size_t freebytes;ck(cudaMemGetInfo(&freebytes,&total));
   std::ofstream report(out+"/build.json");report<<"{\"complete\":true,\"phase\":\""<<phase<<"\",\"rows\":"<<n<<",\"degree\":"<<degree<<",\"pq_dim\":"<<pq<<",\"vq_centers\":"<<vq<<",\"rmm_peak_bytes\":"<<counter.peak<<",\"rmm_current_bytes\":"<<counter.value<<",\"physical_sample_used_bytes\":"<<total-freebytes<<",\"context_baseline_bytes\":"<<total-initialfree<<",\"offline_cap_bytes\":"<<(44ULL<<30)<<",\"matrix_format\":\"3 little-endian uint64 rows,cols,itemsize then contiguous payload\",\"serving_eligible\":false}\n";
  }
  rmm::mr::set_current_device_resource(previous);munmap(map,statbuf.st_size);close(fd);return 0;
 }catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 2;}
}
