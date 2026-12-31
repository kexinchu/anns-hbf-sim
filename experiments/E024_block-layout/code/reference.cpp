// CPU reference for T068. A group is one list intersected with a physical
// block. Build it before splitting by *active* page slots. Bounds never use
// the exact-distance oracle, which is consulted only for safety and diagnostics.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <vector>

namespace {
constexpr int CAP=524288;
constexpr int L=35;
constexpr int MODES=8;
using Band=std::array<uint8_t,8>;
using Lanes=std::array<uint16_t,4>;
struct Item {
    int position;
    int slot;
    float radius;
    Band code;
    bool wins;
};
struct Range {
    float lo,hi;
    Band floor,ceil;
    bool any;
    Range(const Item& x):lo(x.radius),hi(x.radius),floor(x.code),ceil(x.code),any(x.wins){}
    inline void include(const Item& x) {
        lo=std::min(lo,x.radius);
        hi=std::max(hi,x.radius);
        any|=x.wins;
        for (int k=0;k<8;k++) {
            floor[k]=std::min(floor[k],x.code[k]);
            ceil[k]=std::max(ceil[k],x.code[k]);
        }
    }
    inline bool reject_radial(float p,float tau) const {
        const float gap=std::max(0.f,std::max(lo-p,p-hi)-.003f);
        return gap*gap>tau;
    }
    inline bool reject_bands(const float* q,float tau) const {
        float sum=0.f;
        for(int k=0;k<8;k++){
            const float low=floor[k]*(1.f/256.f);
            const float end=ceil[k]==255?INFINITY:(ceil[k]+1)*(1.f/256.f);
            const float gap=std::max(0.f,std::max(low-q[k],q[k]-end)-.0001f);
            sum=std::fma(gap,gap,sum);
        }
        return sum>tau;
    }
};
}

extern "C" void evaluate(int n, int nref,const int* page,const int* slot,
    const int* pos,const int* post,const int* offset,const uint16_t* radius,const Band* bands,
    const float* query,const float* head,const uint32_t* rank,const uint8_t* active,
    const float* d2,const uint8_t* wins,uint8_t* masks,uint16_t* refs,int64_t* stats) {
    assert(n>CAP&&n<=CAP*2);
    std::vector<Lanes> needed(n);
    std::vector<Lanes> discarded(n*MODES);
    std::vector<uint16_t> radial(n*MODES);
    std::vector<uint8_t> perfect(n*MODES);
    std::vector<Item> rec;
    int source=0;
    for(int u=0;u<64*L;u++){
        if(!active[u])continue;
        const int q=u/L,h=rank[u];
        const float tau=d2[q*L+9]+.0001f;
        const float pivot=std::sqrt(d2[u]);
        float qdist[8];
        for(int k=0;k<8;k++){
            float v=0.f;
            for(int t=k*64;t<(k+1)*64;t++){
                const float diff=query[q*512+t]-head[h*512+t];
                v=std::fma(diff,diff,v);
            }
            qdist[k]=std::sqrt(v);
        }
        rec.clear();
        for(int t=offset[h];t<offset[h+1];t++){
            const int physical=pos[post[t]],i=slot[physical/4];
            assert(i>=0 && i<n && page[i]==physical/4 && source<nref);
            rec.push_back({physical,i,_cvtsh_ss(radius[t]),bands[t],bool(wins[source++])});
            ++needed[i][physical%4];
        }
        std::sort(rec.begin(),rec.end(),[](const Item &x,const Item &y){return x.position<y.position;});
        for(int m=1;m<MODES;m++){
            const int shift=m+1; // P=1,2,...,64 pages of four vectors each.
            for(int a=0,z;a<int(rec.size());a=z) {
                const auto& first=rec[a];
                const int block=first.position>>shift;
                Range span(first);
                z=a+1;
                for(;z<int(rec.size()) && (rec[z].position>>shift)==block;z++)span.include(rec[z]);
                const bool radial_cut=span.reject_radial(pivot,tau);
                const bool band_cut=span.reject_bands(qdist,tau);
                const bool cut=radial_cut||band_cut;
                assert(!(span.any && cut));
                auto s=stats+10*(m*2+(first.slot>=CAP));
                ++s[0];s[1]+=cut;s[2]+=radial_cut;s[3]+=band_cut;
                s[4]+=(first.slot<CAP && rec[z-1].slot>=CAP);
                s[5]+=!span.any;
                if(cut || span.any){
                    for(int t=a;t<z;t++){
                        const auto& r=rec[t];
                        const int id=m*n+r.slot;
                        if(cut)++discarded[id][r.position%4];
                        if(radial_cut)++radial[id];
                        if(span.any){
                            perfect[id]=1;
                            ++stats[10*(m*2+(r.slot>=CAP))+9];
                        }
                    }
                }
            }
        }
    }
    assert(source==nref);
    for(int m=0;m<MODES;m++){
        for(int i=0;i<n;i++){
            int total=0,left=0;
            uint8_t mask=0;
            const int id=m*n+i;
            for(int d=0;d<4;d++){
                const int k=needed[i][d]-discarded[id][d];
                assert(k>=0);
                total+=needed[i][d];
                left+=k;
                if(k)mask|=1U<<d;
            }
            assert(total>0 && total<=768 && total-radial[id]>=left);
            masks[id]=mask;
            refs[id]=left;
            auto s=stats+10*(m*2+(i>=CAP));
            s[6]+=total>radial[id];s[7]+=total-radial[id];
            s[8]+=m?perfect[id]:1;
            if(!m)s[9]+=total;
        }
    }
}
