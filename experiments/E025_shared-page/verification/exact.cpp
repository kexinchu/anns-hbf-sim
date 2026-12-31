// T073. Reconstruct page ownership by walking linked posting chains. Independent
// of the GPU owner representation and the CPU reference filter.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <vector>
struct Code {
    uint8_t packed[48];
    float scale, err;
};
static_assert(sizeof(Code)==56);
using U=uint64_t;
struct Count {
    int mask=0,refs=0,first=-1,last=-1,pairs=0;
    bool shared=false;
    U by_query=0,by_row[4]={};
    void add(int q,int h,int row){
        // References to each (query, list) are contiguous along the chain.
        if(last!=((q<<17)|h)){pairs++;last=(q<<17)|h;}
        if(first==-1) first=h;
        else if(first!=h) shared=true;
        mask|=1<<row;refs++;
        by_query|=U(1)<<q;
        by_row[row]|=U(1)<<q;
    }
};
template<int lanes>
static float sum(float (&a)[lanes]){
    for(int d=lanes/2;d;d/=2)for(int i=0;i<d;i++)a[i]+=a[i+d];
    return a[0];
}
static bool live(float z,float err,float tau){
    float u=std::max(0.f,(std::sqrt(z)-err)-0.0001f);
    return u*u<=(tau+.0001f)*1.0001f;
}
static bool box_test(const int8_t* box,const float* pq,float tau){
    float t[32]={};
    for(int i=0;i<96;i++){
        float a=box[i]==-128?-2.f:box[i]/256.f;
        float b=box[96+i]==127?2.f:(box[96+i]+1)/256.f;
        float g=std::max(0.f,std::max(a-pq[i],pq[i]-b));
        t[i%32]=std::fma(g,g,t[i%32]);
    }
    return live(sum(t),0.f,tau);
}
static bool row_test(const Code& c,const float* pq,float tau){
    float t[8]={};
    for(int i=0;i<96;i++){
        int nibble=(c.packed[i/2]>>(4*(i&1)))&15;
        float gap=std::fma(-c.scale,float(nibble-8),pq[i]);
        t[i%8]=std::fma(gap,gap,t[i%8]);
    }
    return live(sum(t),c.err,tau);
}
extern "C" void audit(int n,int m,const int* pages,const int* pos,const int* head,
    const uint8_t* query,const uint8_t* eligible,const float* q,const float* basis,
    const float* tau,const Code* code,const int8_t* box,uint8_t* masks,uint16_t* refs,
    int64_t* totals,int64_t* per_query) {
    float proj[64][96];
    for(int k=0;k<64;k++)for(int d=0;d<96;d++){
        float t[32]={};
        for(int j=0;j<512;j++)t[j%32]=std::fma(q[512*k+j],basis[512*d+j],t[j%32]);
        proj[k][d]=sum(t);
    }
    // Use the actual physical address as a bucket. Reverse insertion preserves
    // query order and makes all references to a query-page pair contiguous.
    std::vector<int> first(7500000,-1),next(m);
    for(int i=m-1;i>=0;i--){
        int p=pos[i]>>2;
        assert(p>=0 && p<7500000);
        next[i]=first[p];first[p]=i;
    }
    int hit=0;
    for(int s=0;s<n;s++){
        int p=pages[s];
        assert(first[p]>=0 && (!s || p>pages[s-1]));
        Count data[6][3];
        int previous=-1,tested=0,kept=0;
        bool in_box=false;
        for(int i=first[p];i!=-1;i=next[i]){
            hit++;
            int k=query[i],r=pos[i]&3;
            if(k!=previous){
                assert(previous<k && k<64);previous=k;
                in_box=box_test(box+192*p,proj[k],tau[k]);
                tested=kept=0;
            }
            if(!(tested&(1<<r))){
                if(row_test(code[pos[i]],proj[k],tau[k]))kept|=1<<r;
                tested|=1<<r;
            }
            bool fine=kept&(1<<r),z=tau[k]==0.f;
            assert(!eligible[i] || (in_box&&fine));
            bool live[6]={true,true,in_box,fine,z||in_box,z||fine};
            for(int a=0;a<6;a++)if(live[a]){
                data[a][0].add(k,head[i],r);
                data[a][1+int(z)].add(k,head[i],r);
            }
        }
        for(int a=0;a<6;a++){
            masks[n*a+s]=data[a][0].mask;
            refs[n*a+s]=data[a][0].refs;
            assert(data[a][0].refs<65536);
            for(int b=0;b<3;b++){
                Count& c=data[a][b];
                auto* t=totals+(((s>=524288)*6+a)*3+b)*10;
                if(data[a][1].refs&&data[a][2].refs)t[8]++;
                if(!c.refs)continue;
                t[9]+=c.pairs;t[0]++;t[1]+=__builtin_popcount(c.mask);t[2]+=c.refs;
                t[3]+=32-__builtin_clz(c.mask)-__builtin_ctz(c.mask);
                t[4]+=__builtin_popcountll(c.by_query);
                for(auto y:c.by_row)t[5]+=__builtin_popcountll(y);
                t[6]+=!!(c.by_query&(c.by_query-1));t[7]+=c.shared;
            }
            U u=data[a][0].by_query;
            for(U x=u;x;x&=x-1){
                int k=__builtin_ctzll(x);
                int64_t* qv=per_query+2*(a*64+k);
                qv[0]++;
                qv[1]+=!(u&(u-1));
            }
        }
    }
    assert(hit==m);
}
