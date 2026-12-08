#include <fstream>
#include <vector>
#include <cstdint>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
int main(int argc,char**argv){
 if(argc!=4)return 2;std::string prefix=argv[1];uint64_t capacity=strtoull(argv[2],nullptr,10);
 uint64_t med,stride;uint32_t type,d,R,n;std::ifstream meta(prefix+"_disk_metadata.bin",std::ios::binary);
 meta.read((char*)&med,8);meta.read((char*)&stride,8);meta.read((char*)&type,4);meta.read((char*)&d,4);meta.read((char*)&R,4);meta.read((char*)&n,4);
 int fd=open((prefix+"_disk.bin").c_str(),O_RDONLY);struct stat st;fstat(fd,&st);
 char*p=(char*)mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);if(p==MAP_FAILED)return 3;
 std::vector<uint8_t>seen(n);std::vector<uint32_t>q;q.reserve(capacity);q.push_back(med);seen[med]=1;
 for(size_t i=0;i<q.size()&&q.size()<capacity;i++){
  uint32_t*row=(uint32_t*)(p+uint64_t(q[i])*stride+d*4);uint32_t degree=*row;
  if(degree>R)return 4;
  for(uint32_t j=1;j<=degree&&q.size()<capacity;j++){uint32_t v=row[j];if(v>=n)return 5;if(!seen[v]){seen[v]=1;q.push_back(v);}}
 }
 std::ofstream f(argv[3],std::ios::binary);f.write((char*)q.data(),q.size()*4);std::cout<<"BFS_CACHE_NODES "<<q.size()<<std::endl;
}
