#pragma once
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

inline uint64_t bc_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

namespace bc_host {
struct PageCache {
  std::unordered_map<uint64_t,uint32_t> slots;
  std::vector<char> payload;
  std::vector<uint64_t> frequencies;
  std::string training_output;
  bool early_promote = false;
  void init(const std::string &graph) {
    early_promote = std::getenv("BC_EARLY_PROMOTE") && std::string(std::getenv("BC_EARLY_PROMOTE"))=="1";
    if (const char *out=std::getenv("BC_TRAIN_RANK_OUT")) {
      struct stat st{};
      if (::stat(graph.c_str(),&st)) throw std::runtime_error("graph stat");
      frequencies.resize((st.st_size+4095)/4096,0);
      training_output=out;
    }
    const char *file=std::getenv("BC_PIPE_CACHE_RANK");
    uint64_t count=std::getenv("BC_PIPE_CACHE_PAGES")?std::stoull(std::getenv("BC_PIPE_CACHE_PAGES")):0;
    if (!count) return;
    if (!file || !training_output.empty()) throw std::runtime_error("invalid cache/training combination");
    std::ifstream in(file,std::ios::binary);
    uint32_t magic=0,n=0;
    in.read((char*)&magic,4);in.read((char*)&n,4);
    if (!in || magic!=0x31504342 || count>n) throw std::runtime_error("cache ranking format/count");
    payload.resize(count*4096);slots.reserve(count);
    int fd=::open(graph.c_str(),O_RDONLY|O_DIRECT);
    void *tmp=nullptr;
    if (fd<0 || posix_memalign(&tmp,4096,4096)) throw std::runtime_error("cache source/buffer");
    for(uint64_t i=0;i<count;++i) {
      uint64_t off=0;in.read((char*)&off,8);
      if (!in || !off || off%4096 || !slots.emplace(off,i).second || ::pread(fd,tmp,4096,off)!=4096)
        throw std::runtime_error("cache fill invalid/short/duplicate");
      std::memcpy(payload.data()+4096*i,tmp,4096);
    }
    free(tmp);::close(fd);
  }
  bool copy(uint64_t offset,uint64_t len,void *buf) const {
    if(len!=4096 || offset%4096) return false;
    const auto it=slots.find(offset);
    if(it==slots.end()) return false;
    std::memcpy(buf,payload.data()+4096ull*it->second,4096);return true;
  }
  void train(uint64_t offset,uint64_t len) {
    if(frequencies.empty()) return;
    if(len!=4096 || offset%4096 || offset/4096>=frequencies.size()) throw std::runtime_error("training read shape");
    __atomic_fetch_add(&frequencies[offset/4096],1ull,__ATOMIC_RELAXED);
  }
  void save_training() {
    if(training_output.empty()) return;
    std::vector<uint64_t> ids;
    for(uint64_t i=1;i<frequencies.size();++i) if(frequencies[i]) ids.push_back(i);
    std::sort(ids.begin(),ids.end(),[&](uint64_t a,uint64_t b){
      return frequencies[a]!=frequencies[b]?frequencies[a]>frequencies[b]:a<b;});
    std::ofstream f(training_output,std::ios::binary);
    uint32_t magic=0x31504342,n=ids.size();f.write((char*)&magic,4);f.write((char*)&n,4);
    std::ofstream counts(training_output+".counts.csv");counts<<"page_offset,count\n";
    for(auto i:ids){uint64_t off=i*4096;f.write((char*)&off,8);counts<<off<<","<<frequencies[i]<<"\n";}
    if(!f || !counts) throw std::runtime_error("training output failure");
  }
};
inline PageCache cache;
struct Read {
  uint64_t node,offset,bytes,select_ns,submit_begin_ns,submit_end_ns,cqe_ns,promote_ns,hit;
};
struct Event {uint64_t ns,kind,id,a,b,c,d;};
}
