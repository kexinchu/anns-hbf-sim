#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <vector>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <cassert>
int main(int argc,char**argv){const size_t N=10000000;int f=open(argv[1],O_RDONLY);assert(f>=0);auto*g=(uint32_t*)mmap(0,N*64*4,PROT_READ,MAP_SHARED,f,0);assert(g!=MAP_FAILED);std::vector<uint32_t> order;order.reserve(N);std::vector<uint32_t> inv(N,UINT32_MAX);uint32_t seed=0;size_t blocks=0;
while(order.size()<N){while(inv[seed]!=UINT32_MAX)++seed;size_t begin=order.size();auto add=[&](uint32_t v){if(v<N&&inv[v]==UINT32_MAX&&order.size()<begin+64){inv[v]=order.size();order.push_back(v);}};add(seed);for(size_t j=begin;j<order.size()&&order.size()<begin+64;++j)for(int k=0;k<64&&order.size()<begin+64;++k)add(g[size_t(order[j])*64+k]);while(order.size()<begin+64){while(inv[seed]!=UINT32_MAX)++seed;add(seed);}++blocks;}
std::ofstream a(argv[2],std::ios::binary);a.write((char*)order.data(),N*4);std::ofstream b(argv[3],std::ios::binary);b.write((char*)inv.data(),N*4);std::cout<<"BLOCKS "<<blocks<<" VECTORS "<<order.size()<<std::endl;
}
