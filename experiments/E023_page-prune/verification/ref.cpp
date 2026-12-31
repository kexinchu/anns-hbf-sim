// CPU opposite traversal to GPU list scans. Process x in original vector-ID order.
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
static inline float warp_l2(const float* q,const float* x) {
    float sum[32] = {};
    for (int a=0;a<512;a+=32)
        for(int j=0;j<32;j++){
            const float diff=q[a+j]-x[a+j];
            sum[j]=std::fma(diff,diff,sum[j]);
        }
    for(int step=16;step>0;step>>=1)
        for(int j=0;j<step;j++)sum[j]+=sum[j+step];
    return sum[0];
}
extern "C" void at_heads(const float* h,const float* q,const uint32_t* heads,float* d){
    for(int i=0;i<2048*35;i++)
        d[i]=warp_l2(q+((i/35)%1024)*512,h+heads[i]*512);
}
extern "C" void evaluate(const char* file,int n,int m,const int* ids,const unsigned short* qid,
                          const float* queries,float* dist) {
    std::vector<int> p(n+1),order(m);
    for(int x=0;x<m;x++){assert(ids[x]>=0 && ids[x]<n); ++p[ids[x]];}
    for(int i=1;i<=n;i++)p[i]+=p[i-1];
    for(int x=0;x<m;x++)order[--p[ids[x]]]=x;
    constexpr int CH=8192;
    std::vector<uint16_t> raw(CH*512);
    FILE* f=std::fopen(file,"rb");
    assert(f && p[0]==0 && p[n]==m);
    for(int start=0;start<n;start+=CH){
        int len=std::min(CH,n-start);
        assert(int(std::fread(raw.data(),1024,len,f))==len);
        for (int j=0;j<len;j++){
            int id=start+j;
            if(p[id]==p[id+1])continue;
            float row[512];
            for(int w=0;w<512;w+=8){
                __m128i src;
                std::memcpy(&src,raw.data()+j*512+w,sizeof(src));
                _mm256_storeu_ps(row+w,_mm256_cvtph_ps(src));
            }
            for(int k=p[id];k<p[id+1];k++){
                int w=order[k];
                dist[w]=warp_l2(queries+512*(qid[w]%1024),row);
            }
        }
        if(start%(CH*512)==0) {
            std::printf("sequential rows %d / %d\n",start+len,n); std::fflush(stdout);
        }
    }
    assert(std::getc(f)==EOF);std::fclose(f);
}
