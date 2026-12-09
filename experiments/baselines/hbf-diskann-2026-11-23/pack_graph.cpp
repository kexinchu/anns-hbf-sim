#include <fstream>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <cstring>
#include <unistd.h>
int main(int argc,char**argv){
 if(argc!=4)return 2;
 std::ifstream base(argv[1],std::ios::binary),graph(argv[2],std::ios::binary);
 uint32_t n,d,R,medoid;uint64_t size,frozen;
 base.read((char*)&n,4);base.read((char*)&d,4);
 graph.read((char*)&size,8);graph.read((char*)&R,4);graph.read((char*)&medoid,4);graph.read((char*)&frozen,8);
 if(!base||!graph||R!=64||d!=512||frozen)return 3;
 std::string prefix=argv[3];size_t stride=d*4+(R+1)*4;
 std::ofstream out(prefix+"_disk.bin",std::ios::binary);
 std::vector<char>buffer(16384*stride,0);std::vector<uint32_t>nbrs(R);
 for(uint32_t begin=0;begin<n;begin+=16384){uint32_t count=std::min(16384u,n-begin);
  for(uint32_t j=0;j<count;j++){char*p=buffer.data()+j*stride;base.read(p,d*4);uint32_t degree;graph.read((char*)&degree,4);
   if(degree==0||degree>R)return 4;graph.read((char*)nbrs.data(),degree*4);std::sort(nbrs.begin(),nbrs.begin()+degree);
   degree=std::unique(nbrs.begin(),nbrs.begin()+degree)-nbrs.begin();
   memcpy(p+d*4,&degree,4);memset(p+d*4+4,0,R*4);memcpy(p+d*4+4,nbrs.data(),degree*4);
  }out.write(buffer.data(),count*stride);if(begin%1048576==0)std::cout<<begin<<std::endl;
 }
 if(!base||!graph||!out)return 5;out.close();
 std::ofstream meta(prefix+"_disk_metadata.bin",std::ios::binary);uint64_t m=medoid,s=stride;uint32_t type=2;
 meta.write((char*)&m,8);meta.write((char*)&s,8);meta.write((char*)&type,4);meta.write((char*)&d,4);meta.write((char*)&R,4);meta.write((char*)&n,4);meta.close();
 // Sparse logical DiskANN sector file: header is real; data sectors are supplied
 // by the explicit packed reader adapter, never by this file's zero holes.
 std::ofstream logical(prefix+"_disk.index",std::ios::binary);char header[4096]={};uint32_t rows=9,cols=1;
 uint64_t vals[]={n,d,medoid,stride,1,0,0,0,(uint64_t(n)+1)*4096};memcpy(header,&rows,4);memcpy(header+4,&cols,4);memcpy(header+8,vals,sizeof(vals));logical.write(header,4096);logical.close();
 if(getenv("HBF_MATERIALIZE")){
  std::ifstream packed(prefix+"_disk.bin",std::ios::binary);
  std::ofstream pages(prefix+"_disk.index",std::ios::binary|std::ios::app);
  std::vector<char>pagebuf(16384*4096,0);
  for(uint32_t begin=0;begin<n;begin+=16384){uint32_t count=std::min(16384u,n-begin);
   packed.read(buffer.data(),count*stride);
   for(uint32_t j=0;j<count;j++)memcpy(pagebuf.data()+size_t(j)*4096,buffer.data()+j*stride,stride);
   pages.write(pagebuf.data(),size_t(count)*4096);
  }
  if(!packed||!pages)return 7;
 }else if(truncate((prefix+"_disk.index").c_str(),vals[8]))return 6;
 std::cout<<"PACKED_DONE N="<<n<<" stride="<<stride<<" logical_bytes="<<vals[8]<<std::endl;
}
