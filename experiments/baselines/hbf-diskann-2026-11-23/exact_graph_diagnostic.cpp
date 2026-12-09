// Correctness diagnostic only: not a performance baseline or an 8 GiB serving implementation.
#include <fstream>
#include <vector>
#include <queue>
#include <unordered_set>
#include <algorithm>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>
using Item=std::pair<float,uint32_t>;
int main(int argc,char**argv){
 if(argc!=5)return 2;std::string prefix=argv[1];int L=atoi(argv[3]);
 uint64_t med,stride;uint32_t type,d,R,n;std::ifstream meta(prefix+"_disk_metadata.bin",std::ios::binary);
 meta.read((char*)&med,8);meta.read((char*)&stride,8);meta.read((char*)&type,4);meta.read((char*)&d,4);meta.read((char*)&R,4);meta.read((char*)&n,4);
 int fd=open((prefix+"_disk.bin").c_str(),O_RDONLY);struct stat st;fstat(fd,&st);char*p=(char*)mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
 std::ifstream qf(argv[2],std::ios::binary);uint32_t nq,qd;qf.read((char*)&nq,4);qf.read((char*)&qd,4);if(qd!=d)return 3;
 qf.seekg(8+size_t(256)*d*4);std::vector<float>q(size_t(32)*d);qf.read((char*)q.data(),q.size()*4);std::vector<uint32_t>ids(32*10),expanded(32),seen_count(32);
 #pragma omp parallel for num_threads(8)
 for(int qi=0;qi<32;qi++){
  auto distance=[&](uint32_t id){float s=0;float*v=(float*)(p+uint64_t(id)*stride);
   #pragma omp simd reduction(+:s)
   for(unsigned j=0;j<d;j++){float z=v[j]-q[qi*d+j];s+=z*z;}return s;};
  std::priority_queue<Item> best;std::priority_queue<Item,std::vector<Item>,std::greater<Item>>front;
  std::unordered_set<uint32_t>seen;seen.insert(med);auto seed=Item(distance(med),med);best.push(seed);front.push(seed);
  while(!front.empty()){
   auto u=front.top();front.pop();if(best.size()==size_t(L)&&u>best.top())break;expanded[qi]++;
   uint32_t*adj=(uint32_t*)(p+uint64_t(u.second)*stride+d*4);unsigned degree=*adj;
   for(unsigned j=1;j<=degree;j++){auto v=adj[j];if(seen.insert(v).second){Item x(distance(v),v);if(best.size()<size_t(L)||x<best.top()){best.push(x);front.push(x);if(best.size()>size_t(L))best.pop();}}}
  }
  seen_count[qi]=seen.size();std::vector<Item>sorted;while(!best.empty()){sorted.push_back(best.top());best.pop();}std::sort(sorted.begin(),sorted.end());for(int k=0;k<10;k++)ids[qi*10+k]=sorted[k].second;
 }
 std::ofstream out(argv[4],std::ios::binary);out.write((char*)ids.data(),ids.size()*4);
 std::cout<<"EXACT_GRAPH_DIAGNOSTIC L="<<L<<std::endl;for(int qi=0;qi<32;qi++)std::cout<<qi<<","<<expanded[qi]<<","<<seen_count[qi]<<std::endl;
}
