#include "pq_flash_index.h"
#include "aligned_file_reader.h"
#include "linux_aligned_file_reader.h"
#include "percentile_stats.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>
#include <chrono>
#include <fstream>
#include <iostream>
using Clock=std::chrono::steady_clock;
static thread_local std::vector<std::vector<uint32_t>> *trace=nullptr;
class MemoryReader: public AlignedFileReader {
 public:
  int fd=-1;char* data=nullptr;size_t length=0;bool packed=false;
  IOContext& get_ctx() override {static thread_local IOContext c=0;return c;}
  void register_thread() override {} void deregister_thread() override {}
  void deregister_all_threads() override {}
  void open(const std::string& f) override {
    const char* path=getenv("HBF_PACKED_GRAPH");packed=path!=nullptr;
    fd=::open(packed?path:f.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("open");
    struct stat s;fstat(fd,&s);length=s.st_size;
    data=(char*)mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0);
    if(data==MAP_FAILED)throw std::runtime_error("mmap");
  }
  void close() override {if(data){munmap(data,length);data=nullptr;}if(fd>=0){::close(fd);fd=-1;}}
  void read(std::vector<AlignedRead>& requests,IOContext&,bool=false) override {
    if(trace){trace->emplace_back();for(auto&r:requests)for(uint64_t k=0;k<r.len;k+=4096)trace->back().push_back((r.offset+k)/4096);}
    for(auto&r:requests){if(packed){
      if(r.offset<4096||r.len!=4096)throw std::runtime_error("packed LAION adapter requires one node per sector");
      size_t off=(r.offset/4096-1)*2308;if(off+2308>length)throw std::runtime_error("range");
      memset(r.buf,0,4096);memcpy(r.buf,data+off,2308);
    }else{if(r.offset+r.len>length)throw std::runtime_error("range");memcpy(r.buf,data+r.offset,r.len);}}
  }
  ~MemoryReader(){close();}
};
int main(int argc,char**argv){
 if(argc!=10){std::cerr<<"prefix queries offset count L W threads cache_nodes outprefix\n";return 2;}
 std::string prefix=argv[1],qp=argv[2],out=argv[9];
 int offset=atoi(argv[3]),n=atoi(argv[4]),L=atoi(argv[5]),W=atoi(argv[6]),threads=atoi(argv[7]);
 uint64_t cache_nodes=strtoull(argv[8],nullptr,10);
 omp_set_num_threads(threads);
 float*queries;size_t nq,d,ad;diskann::load_aligned_bin<float>(qp,queries,nq,d,ad);
 if(offset+n>nq)return 3;
 std::shared_ptr<AlignedFileReader> reader;
 if(getenv("HBF_NATIVE_READER"))reader=std::make_shared<LinuxAlignedFileReader>();
 else reader=std::make_shared<MemoryReader>();
 diskann::PQFlashIndex<float> idx(reader,diskann::Metric::L2);
 if(idx.load(threads,prefix.c_str()))return 4;
 if(cache_nodes){std::vector<uint32_t>nodes;idx.cache_bfs_levels(cache_nodes,nodes,false);idx.load_cache_list(nodes);
  std::ofstream cache(out+".cache",std::ios::binary);cache.write((char*)nodes.data(),nodes.size()*4);}
 std::vector<uint64_t>ids(size_t(n)*10);std::vector<float>dist(size_t(n)*10);
 std::vector<diskann::QueryStats>stats(n);
 std::vector<std::vector<std::vector<uint32_t>>>traces(n);
 // Warm code paths on a separate query; this does not add nodes to the fixed native cache.
 uint64_t warm_ids[10];float warm_dist[10];idx.cached_beam_search(queries,10,L,warm_ids,warm_dist,W);
 auto start=Clock::now();
 #pragma omp parallel for schedule(dynamic,1)
 for(int i=0;i<n;i++){trace=&traces[i];idx.cached_beam_search(queries+(offset+i)*ad,10,L,ids.data()+i*10,dist.data()+i*10,W,false,&stats[i]);trace=nullptr;}
 double trace_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
 {std::ofstream f(out+".trace",std::ios::binary);uint32_t nn=n;f.write((char*)&nn,4);for(auto&q:traces){uint32_t nr=q.size();f.write((char*)&nr,4);for(auto&r:q){uint32_t np=r.size();f.write((char*)&np,4);f.write((char*)r.data(),np*4);}}}
 {std::ofstream f(out+".ids",std::ios::binary);f.write((char*)ids.data(),ids.size()*8);}
 {std::ofstream f(out+".stats.csv");f<<"query,total_us,io_us,cpu_us,reads,hops,comparisons,cache_hits\n";for(int i=0;i<n;i++){auto&s=stats[i];f<<offset+i<<","<<s.total_us<<","<<s.io_us<<","<<s.cpu_us<<","<<s.n_ios<<","<<s.n_hops<<","<<s.n_cmps<<","<<s.n_cache_hits<<"\n";}}
 // Uninstrumented native retrieval timing, using exactly the same index and cache.
 std::ofstream f(out+".timing.csv");f<<"batch,repeat,offset,ms\n";
 for(int B:{64,128,256,512,1024,2048,4096})if(B<=n)for(int rep=0;rep<2;rep++)for(int begin=0;begin+B<=n;begin+=B){
  auto t=Clock::now();
  #pragma omp parallel for schedule(dynamic,1)
  for(int j=0;j<B;j++){int i=begin+j;idx.cached_beam_search(queries+(offset+i)*ad,10,L,ids.data()+i*10,dist.data()+i*10,W);}
  f<<B<<","<<rep<<","<<begin<<","<<std::chrono::duration<double,std::milli>(Clock::now()-t).count()<<"\n";f.flush();
 }
 std::cout<<"DONE trace_ms="<<trace_ms<<" cache_nodes="<<cache_nodes<<std::endl;
 diskann::aligned_free(queries);
}
