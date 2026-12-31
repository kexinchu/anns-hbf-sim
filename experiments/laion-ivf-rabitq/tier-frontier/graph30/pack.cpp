// Translate disk CAGRA's permuted rows + edges to corpus IDs, pack graph and
// source FP16 vector into the same physical page, and canonicalize adjacency.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

struct Node {
    uint16_t raw[512];
    uint32_t degree, edges[64];
};
static_assert(sizeof(Node)==1284);
struct Page { Node node[3]; char pad[244]; };
static_assert(sizeof(Page)==4096);
struct Change { uint32_t source,slot,target; };

template<typename T>
const T* map_payload(const char* path, size_t expected, bool header) {
    int fd=open(path,O_RDONLY);
    struct stat st;
    if(fd<0||fstat(fd,&st)) { perror(path); std::exit(2); }
    size_t total=st.st_size, payload=expected*sizeof(T);
    if(total<payload || (header && total-payload>16384)) std::exit(3);
    if (!header) total=payload;
    char* mem=static_cast<char*>(mmap(nullptr,total,PROT_READ,MAP_SHARED,fd,0));
    if(mem==MAP_FAILED) {perror("mmap");std::exit(4);}
    close(fd);
    return reinterpret_cast<const T*>(mem+total-payload);
}

int main(int argc,char**argv) {
    if(argc!=7) return 1;
    const uint32_t n=std::stoul(argv[1]);
    const auto* data = map_payload<uint16_t>(argv[2],size_t(n)*512,false);
    const auto* graph = map_payload<uint32_t>(argv[3],size_t(n)*64,true);
    const auto* ids = map_payload<uint32_t>(argv[4],n,true);
    std::vector<uint32_t> inverse(n,UINT32_MAX);
    for(uint32_t i=0;i<n;++i) {
        if(ids[i]>=n||inverse[ids[i]]!=UINT32_MAX) return 5;
        inverse[ids[i]]=i;
    }
    std::ifstream rf(argv[5],std::ios::binary);
    if(!rf) return 6;
    std::map<uint32_t,std::vector<Change>> change;
    Change c;
    while(rf.read(reinterpret_cast<char*>(&c),sizeof(c))) {
        if(c.source>=n||c.target>=n||c.slot>=64) return 7;
        change[c.source].push_back(c);
    }
    if(!rf.eof()||rf.gcount()) return 8;
    int fd=open(argv[6],O_WRONLY|O_CREAT|O_TRUNC,0644);
    if(fd<0) return 9;
    const uint32_t total_pages=(n+2)/3;
    constexpr uint32_t chunk=8192;
    std::vector<Page> pages(chunk);
    uint64_t edges=0;
    uint32_t min_degree=64;
    for(uint32_t start=0;start<total_pages;start+=chunk) {
        uint32_t count=std::min(chunk,total_pages-start);
        #pragma omp parallel for schedule(static) reduction(+:edges) reduction(min:min_degree)
        for(uint32_t i=0;i<count;++i) {
            Page& page=pages[i];
            std::memset(&page,0,sizeof(Page));
            for(int j=0;j<3;++j) {
                uint32_t id=3*(start+i)+j;
                if(id>=n) continue;
                Node& r=page.node[j];
                std::memcpy(r.raw,data+size_t(id)*512,1024);
                uint32_t u=inverse[id];
                std::array<uint32_t,64> row;
                std::memcpy(row.data(),graph+size_t(u)*64,256);
                if(!change.empty()) {
                    auto it=change.find(u);
                    if(it!=change.end()) for(const auto& fix:it->second) row[fix.slot]=fix.target;
                }
                for(auto& v:row) { if(v>=n) std::abort(); v=ids[v]; }
                std::sort(row.begin(),row.end());
                for(auto v:row) if(v!=id && (!r.degree||r.edges[r.degree-1]!=v)) r.edges[r.degree++]=v;
                if(!r.degree) std::abort();
                min_degree=std::min(min_degree,r.degree);
                edges+=r.degree;
            }
        }
        const size_t bytes=size_t(count)*sizeof(Page);
        auto* ptr=reinterpret_cast<char*>(pages.data());
        size_t written=0;
        while(written<bytes) {
            ssize_t ret=write(fd,ptr+written,bytes-written);
            if(ret<0&&errno==EINTR) continue;
            if(ret<=0) return 10;
            written+=ret;
        }
        if(start%(32*chunk)==0) std::cout<<"packed "<<start+count<<"/"<<total_pages<<std::endl;
    }
    if(fsync(fd)||close(fd)) return 11;
    std::cout<<"nodes "<<n<<" pages "<<total_pages<<" directed edges "<<edges
             <<" min degree "<<min_degree<<" mean degree "<< double(edges)/n<<std::endl;
}
