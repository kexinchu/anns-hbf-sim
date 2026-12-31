// Generate decisions only. Elapsed CPU and filesystem time never enter the replay.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unordered_set>
#include <vector>
#include <unistd.h>
using U = uint32_t;
constexpr U N=30000000, Q=1024, K=256, S=128, I=128;
const std::string ace="build/tier30/graph/ace/";
struct Mapping {
    int fd; size_t offset;
    char* ptr;
    Mapping(std::string path, size_t bytes, size_t h=128): fd(open(path.c_str(),O_RDONLY)),offset(h) {
        struct stat st{};
        assert(fd>=0 && !fstat(fd,&st) && size_t(st.st_size)==bytes+offset);
        ptr=(char*)mmap(nullptr,bytes+offset,PROT_READ,MAP_SHARED,fd,0);
        assert(ptr!=MAP_FAILED && !madvise(ptr,bytes+offset,MADV_RANDOM));
        ptr+=offset;
    }
    void hint(U id, U stride) {
        const size_t a=size_t(id)*stride+offset;
        // One or two host pages. The virtual HBF layout excludes headers.
        int rc=posix_fadvise(fd,a,stride,POSIX_FADV_WILLNEED);
        assert(rc==0);
    }
};
struct Candidate {
    float d;
    U id;
    bool used;
};
struct Search {
    std::vector<Candidate> beam;
    std::vector<U> parents, fresh;
    std::unordered_set<U> visited;
    void add(U v) {
        assert(v<N);
        if(visited.insert(v).second)fresh.push_back(v);
    }
};
// 8 FP32 accumulators, then a left-to-right FP32 reduction. No fast math.
float distance(const uint16_t *x, const float *q){
    auto acc=_mm256_setzero_ps();
    for(int k=0;k<512;k+=8){
        auto a=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x+k)));
        auto d=_mm256_sub_ps(a,_mm256_loadu_ps(q+k));
        acc=_mm256_add_ps(acc,_mm256_mul_ps(d,d));
    }
    float buf[8];_mm256_storeu_ps(buf,acc);
    float result=0;
    for(float v:buf) result+=v;
    assert(std::isfinite(result));
    return result;
}
void emit(std::ofstream& out,const std::vector<U>& ids){
    U n=ids.size();
    out.write((char*)&n,4);
    if(n) out.write((const char*)ids.data(),n*4);
}
int main(int argc,char**argv){
    assert(argc==2);
    const std::string base=std::string(argv[1])+"/";
    Mapping g(ace+"cagra_graph.npy",N*256ull), x("/data/laion-strict256/30m.f16",N*1024ull,0),
        m(ace+"dataset_mapping.npy",N*4ull),
        q("build/laion-ivf/graph-v1/query.npy",4096ull*512*4);
    const U *map=(U*)m.ptr;
    assert(!posix_fadvise(m.fd,0,0,POSIX_FADV_SEQUENTIAL));
    std::vector<char> found(N);
    for(U i=0;i<N;i++){assert(map[i]<N && !found[map[i]]); found[map[i]]=1;}
    std::vector<Search> searches(Q);
    std::ofstream trace(base+"visits.bin",std::ios::binary), result(base+"answers.bin",std::ios::binary);
    for(U i=0;i<Q;i++) {
        std::mt19937 gen(0x128394u^i);
        while(searches[i].fresh.size()<S) searches[i].add(gen()%N);
    }
    for(U t=0;t<=I;t++){
        if(t){
            for(auto& s:searches){
                s.fresh.clear();s.parents.clear();
                for(auto& c:s.beam) if(!c.used){
                    c.used=true;s.parents.push_back(c.id);g.hint(c.id,256);
                    if(s.parents.size()==2)break;
                }
            }
            for(auto& s:searches)for(U v:s.parents) {
                auto nbr=(const U*)g.ptr+size_t(v)*64;
                for(int j=0;j<64;j++)s.add(nbr[j]);
            }
        }
        size_t count=0;
        for(auto& s:searches)count+=s.fresh.size();
        // Bounded lookahead on host files only. All admitted virtual reads are
        // regenerated from visits.bin in original B4 order, including hits here.
        for(int i=-4;i<(int)Q;i++){
            if(i+4<(int)Q)for(U id:searches[i+4].fresh)x.hint(map[id],1024);
            if(i<0)continue;
            auto& s=searches[i];
            for(U id:s.fresh){
                float d=distance((const uint16_t*)x.ptr+size_t(map[id])*512,(const float*)q.ptr+i*512);
                s.beam.push_back({d,id,false});
            }
            std::sort(s.beam.begin(),s.beam.end(),[&](const Candidate&a,const Candidate&b){
                return a.d==b.d?map[a.id]<map[b.id]:a.d<b.d;
            });
            if(s.beam.size()>K)s.beam.resize(K);
            emit(trace,s.parents); emit(trace,s.fresh);
            for(int k=0;k<10;k++){
                result.write((const char*)&map[s.beam[k].id],4);
                result.write((const char*)&s.beam[k].d,4);
            }
        }
        trace.flush();result.flush();assert(trace && result);
        std::cout<<"iteration "<<t<<" fresh "<<count<<std::endl;
    }
}
