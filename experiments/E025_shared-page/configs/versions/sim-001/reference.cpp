// T072. CPU page-major replay. Group the original posting references into
// physical slots before any tests. Never consult the exact-distance bits for
// decisions. Each qualifying bit is checked after both decisions are made.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using Bits=uint64_t;
constexpr int MODES=6, COHORTS=3, SLAB=524288;
constexpr int FIELDS=10, QFIELDS=4;
struct Code {
    uint8_t data[48];
    float scale,err;
};
struct Box { int8_t lo[96],hi[96]; };
static_assert(sizeof(Code)==56 && sizeof(Box)==192);
template<int W> inline float sum(float (&v)[W]) {
    for(int k=W/2;k;k/=2)
        for(int i=0;i<k;i++)v[i]+=v[i+k];
    return v[0];
}
inline bool keep(float s,float e,float tau) {
    const float gap=std::max(0.f,(std::sqrt(s)-e)-.0001f);
    return !(gap*gap>(tau+.0001f)*1.0001f);
}
inline bool within(const Box& box,const float* p,float tau) {
    float v[32]={};
    for(int d=0;d<96;d++){
        float a=box.lo[d]==-128?-2.f:float(box.lo[d])/256.f;
        float z=box.hi[d]==127?2.f:float(box.hi[d]+1)/256.f;
        float delta=std::max(0.f,std::max(a-p[d],p[d]-z));
        v[d%32]=std::fma(delta,delta,v[d%32]);
    }
    return keep(sum(v),0.f,tau);
}
inline bool fine(const Code& row,const float* p,float tau) {
    float v[8]={};
    for(int d=0;d<96;d++){
        const int z=((row.data[d/2]>>(4*(d%2)))&15)-8;
        float delta=std::fma(-row.scale,float(z),p[d]);
        v[d%8]=std::fma(delta,delta,v[d%8]);
    }
    return keep(sum(v),row.err,tau);
}
struct Stats {
    Bits queries=0;
    int mask=0,refs=0,pairs=0,first=-1,last=-1,intersections=0;
    bool multi=false;
    inline void add(int h,int q,int row,bool new_row){
        if(!refs)first=h;
        multi|=(first!=h);
        ++refs;
        queries|=1ULL<<q;
        mask|=1<<row;
        pairs+=new_row;
        const int tag=h*64+q;
        intersections+=(tag!=last);
        last=tag;
    }
    inline void save(int64_t* out,bool overlap) const {
        if(!refs)return;
        out[0]++;
        out[1]+=__builtin_popcount(mask);
        out[2]+=refs;
        out[3]+=32-__builtin_clz(mask)-__builtin_ctz(mask);
        out[4]+=__builtin_popcountll(queries);
        out[5]+=pairs;
        out[6]+=bool(queries&(queries-1));
        out[7]+=multi;
        out[8]+=overlap;
        out[9]+=intersections;
    }
};
struct Item { int q,h,row,important; };
}

extern "C" void evaluate(int n,int nref,const int* page,const int* slot,
    const int* pos,const int* post,const int* offset,const uint32_t* rank,
    const uint8_t* active,const float* tau,const float* query,const float* basis,
    const Code* code,const Box* box,const uint8_t* wins,
    uint8_t* masks,uint16_t* refs,int64_t* stats,int64_t* per_query) {
    assert(SLAB<n&&n<=SLAB*2);
    float proj[64][96];
    for(int q=0;q<64;q++)
        for(int d=0;d<96;d++){
            float dot[32]={};
            for(int k=0;k<512;k++)
                dot[k%32]=std::fma(basis[d*512+k],query[q*512+k],dot[k%32]);
            proj[q][d]=sum(dot);
        }
    // Stable buckets preserve query/list order. Head ID is unique per query.
    std::vector<int> at(n+1),place(nref);
    std::vector<Item> grouped(nref);
    int source=0;
    for(int u=0;u<64*35;u++)if(active[u]){
        const int h=rank[u];
        for(int t=offset[h];t<offset[h+1];t++){
            int p=pos[post[t]],i=slot[p/4];
            assert(i>=0&&i<n&&page[i]==p/4&&source<nref);
            ++at[i+1];
            place[source++]=(i<<2)|(p%4);
        }
    }
    assert(source==nref);
    std::partial_sum(at.begin(),at.end(),at.begin());
    auto cursor=at;
    source=0;
    for(int u=0;u<64*35;u++)if(active[u]){
        const int h=rank[u],q=u/35;
        for(int t=offset[h];t<offset[h+1];t++){
            int x=place[source];
            grouped[cursor[x/4]++]={q,h,x%4,wins[source++]};
        }
    }
    for(int i=0;i<n;i++){
        const int p=page[i];
        Bits seen=0,live=0,owners[4]={},rows[4]={};
        Stats s[MODES][COHORTS];
        assert(cursor[i]==at[i+1]&&at[i+1]>at[i]);
        for(int t=at[i];t<at[i+1];t++){
            const auto [q,h,r,important]=grouped[t];
            const Bits bit=1ULL<<q;
            const bool first=!(seen&bit),first_row=!(owners[r]&bit);
            if(first){
                seen|=bit;
                if(within(box[p],proj[q],tau[q]))live|=bit;
            }
            if(first_row){
                owners[r]|=bit;
                if(fine(code[4*p+r],proj[q],tau[q]))rows[r]|=bit;
            }
            const bool a=live&bit,b=rows[r]&bit,zero=tau[q]==0.f;
            assert(!important || (a && b));
            const bool pass[MODES]={true,true,a,b,a||zero,b||zero};
            // All references to a surviving tuple count towards score work.
            for(int m=0;m<MODES;m++)if(pass[m]){
                Stats& all=s[m][0];
                auto z=per_query+(m*64+q)*QFIELDS;
                z[0]+=!(all.queries&bit);
                z[1]+=first_row;
                ++z[2];
                all.add(h,q,r,first_row);
                s[m][1+zero].add(h,q,r,first_row);
            }
        }
        for(int m=0;m<MODES;m++){
            const auto& a=s[m][0];
            assert(a.refs<=768);
            masks[m*n+i]=a.mask;
            refs[m*n+i]=a.refs;
            if(a.queries && !(a.queries&(a.queries-1)))
                ++per_query[QFIELDS*(m*64+__builtin_ctzll(a.queries))+3];
            const bool cross=s[m][1].refs&&s[m][2].refs;
            for(int c=0;c<COHORTS;c++)
                s[m][c].save(stats+(((m*2+(i>=SLAB))*COHORTS+c)*FIELDS),cross);
        }
    }
}
