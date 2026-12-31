// T065. CPU binary32 emulation of the projected query dot tree, with
// nearest-even half widening. Output byte is a set of surviving policies.
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <cassert>
struct Row {
    uint8_t hi_lo[48];
    float a, epsilon;
};
static_assert(sizeof(Row)==56);
extern "C" void check_batch(const float* basis,const float* q,const Row* code,
                           const uint16_t* radii,const int* ids,const int* lists,const int* slab,
                           const float* initial,const float* updated,uint8_t* keep,const float* final,uint8_t* hindsight) {
    for(int b=0;b<64;b++){
        float proj[96];
        for(int i=0;i<96;i++){
            float dot[32]={};
            for(int j=0;j<512;j++)
                dot[j%32]=std::fma(basis[i*512+j],q[b*512+j],dot[j%32]);
            for(int s=16;s;s/=2)
                for(int j=0;j<s;j++)dot[j]+=dot[j+s];
            proj[i]=dot[0];
        }
        for(int u=0;u<35;u++){
            const int* info=lists+4*(35*b+u);
            const int count=info[0],start=info[1],rid=info[2];
            float h=std::sqrt(initial[b*35+u]);
            const float tau=initial[b*35+9];
            for(int p=0;p<count;p++){
                const int k=start+p;
                const float bar=slab[k]<524288 ? tau : updated[b];
                assert(bar<=tau && rid+p<82527928 && ids[k]>=0 && ids[k]<30000000);
                const auto& row=code[ids[k]];
                float r=_cvtsh_ss(radii[rid+p]);
                float lb0=std::fmax(0.f,std::fabs(h-r)-.003f);
                float v=0;
                for(int d=0;d<96;d++){
                    int y=(row.hi_lo[d/2]>>(4*(d%2)))&15;
                    float delta=std::fma(-row.a,float(y-8),proj[d]);
                    v=std::fma(delta,delta,v);
                }
                float lb1=std::fmax(0.f,(std::sqrt(v)-row.epsilon)-.0001f);
                float d0=lb0*lb0, d1=lb1*lb1;
                hindsight[k]=(d0<=final[b]+.0001f) | ((d1<=(final[b]+.0001f)*1.0001f)<<1);
                keep[k]=1 | ((d0<=tau+.0001f)<<1) | ((d1<=(tau+.0001f)*1.0001f)<<2)
                          | ((d0<=bar+.0001f)<<3) | ((d1<=(bar+.0001f)*1.0001f)<<4);
            }
        }
    }
}
