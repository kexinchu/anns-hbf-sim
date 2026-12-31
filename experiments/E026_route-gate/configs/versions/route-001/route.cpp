// Batched CPU counterfactual. Demand is settled before the E004 page lookup.
// Each query has an unfiltered path and three alternative filters. Calculate
// once per path then replay the six route cutoffs using monotone row retention.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cassert>
#include <numeric>
#include <immintrin.h>
namespace {
struct Code { uint8_t data[48]; float scale,err; };
static_assert(sizeof(Code)==56);
template<int W> inline float reduce(float (&v)[W]){
    for(int j=W/2;j;j/=2)for(int i=0;i<j;i++)v[i]+=v[i+j];
    return v[0];
}
inline bool pca(const Code& row,const float* p,float tau) {
    float v[8]={};
    for(int d=0;d<96;d++){
        const int z=((row.data[d/2]>>(4*(d%2)))&15)-8;
        float delta=std::fma(-row.scale,float(z),p[d]);
        v[d%8]=std::fma(delta,delta,v[d%8]);
    }
    const float lb=std::max(0.f,std::sqrt(reduce(v))-row.err-.0001f);
    return !(lb*lb>(tau+.0001f)*1.0001f);
}
inline bool outside(float distance,float tau){
    float a=std::max(0.f,distance-.003f);
    return a*a>tau+.0001f;
}
// Half radii are nonnegative. The two monotone predicates keep all ties.
inline int edge(const uint16_t* sorted,int n,float pivot,float tau,bool end){
    int lo=0,hi=n;
    while(lo<hi){
        int m=lo+(hi-lo)/2;
        float a=_cvtsh_ss(sorted[m]);
        bool before=end?!outside(a-pivot,tau):outside(pivot-a,tau);
        if(before)lo=m+1;else hi=m;
    }
    return lo;
}
struct Page {uint8_t last[3][2][4]={};};
struct PerQuery {int lists,records,viable,drop[3],kept[3],partial[3];};
static_assert(sizeof(PerQuery)==12*sizeof(int));
}
// One extra sorted half radius and one local posting offset per reference.
extern "C" void prepare(int nh,const int* off,const uint16_t* radius,uint16_t* sorted,uint16_t* order){
    for(int h=0;h<nh;h++){
        int s=off[h],n=off[h+1]-s;
        assert(n>=0 && n<=4096);
        auto* p=order+s;
        std::iota(p,p+n,0);
        std::sort(p,p+n,[&](int a,int b){return radius[s+a]<radius[s+b];});
        for(int i=0;i<n;i++)sorted[s+i]=radius[s+p[i]];
    }
}
extern "C" void simulate(int n,int nref,const int* slot,const int* pos,const int* post,
        const int* off,const uint32_t* heads,const float* d,const uint8_t* active,
        const float* query,const float* basis,const Code* codes,const uint16_t* rad,
        const uint16_t* sorted,const uint16_t* order,const uint8_t* wins,
        const uint8_t* trigger,PerQuery* result,int64_t* stats){
    auto* pages=new Page[n]{};
    int source=0;
    for(int q=0;q<64;q++){
        float pq[96];
        for(int k=0;k<96;k++){
            float v[32]={};
            for(int i=0;i<512;i++)v[i%32]=std::fma(query[q*512+i],basis[k*512+i],v[i%32]);
            pq[k]=reduce(v);
        }
        const float tau=d[35*q+9];
        const int cohort=tau==0.f;
        auto& out=result[q];assert(1<=trigger[q]&&trigger[q]<=6);
        for(int j=q*35;j<(q+1)*35;j++)if(active[j]){
            int h=heads[j],s=off[h],len=off[h+1]-s;
            assert(len>0);
            float a=std::sqrt(d[j]);
            bool whole=!(outside(_cvtsh_ss(sorted[s])-a,tau)||outside(a-_cvtsh_ss(sorted[s+len-1]),tau));
            int lo=edge(sorted+s,len,a,tau,false),hi=edge(sorted+s,len,a,tau,true);
            assert(lo<=hi && (whole || lo==hi));
            out.lists++;out.records+=len;
            int passed[3]={};
            for(int r=0;r<len;r++){
                int u=order[s+r],ref=s+u,id=post[ref];
                bool keep[]={whole,lo<=r&&r<hi,pca(codes[id],pq,tau)};
                // Cross-check interval endpoints on every reference, even excluded ones.
                assert(keep[1]==!outside(std::abs(a-_cvtsh_ss(rad[ref])),tau));
                assert(source+u<nref);
                bool required=wins[source+u];
                out.viable+=required;
                assert(!required||(keep[0]&&keep[1]&&keep[2]));
                int x=pos[id],i=slot[x/4];assert(i>=0&&i<n);
                for(int k=0;k<3;k++){
                    passed[k]+=keep[k];
                    uint8_t level=keep[k]?7:trigger[q];
                    auto& cell=pages[i].last[k][cohort][x%4];
                    cell=std::max(cell,level);
                }
            }
            for(int k=0;k<3;k++){
                out.drop[k]+=(passed[k]==0);
                out.kept[k]+=passed[k];
                out.partial[k]+=(passed[k]>0 && passed[k]<len);
            }
            source+=len;
        }
    }
    assert(source==nref);
    // A physical row survives through the last cutoff of any consumer.
    // Histogram the resulting 4-bit masks, separately and after query union.
    for(int i=0;i<n;i++)for(int k=0;k<3;k++){
        auto& m=pages[i].last[k];
        bool cross=m[1][0]||m[1][1]||m[1][2]||m[1][3];
        for(int cut=k?1:0;cut<=6;cut++){
            int row=cut?6*k+cut:0;
            unsigned a=0,b=0;
            for(int j=0;j<4;j++)a|=unsigned(m[0][j]>cut)<<j;
            if(cross)for(int j=0;j<4;j++)b|=unsigned(m[1][j]>cut)<<j;
            ++stats[(row*3)*16+(a|b)];
            ++stats[(row*3+1)*16+a];
            ++stats[(row*3+2)*16+b];
        }
    }
    delete[] pages;
}
