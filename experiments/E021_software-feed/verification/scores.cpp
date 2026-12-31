// Scalar CPU equivalent for a CUDA warp's FP32 fused distances and shuffle tree.
#include <cmath>
#include <cstdint>
#include <cstring>
extern "C" void measure(const float* vectors,const float* queries,const uint32_t* rank,
        int rows,int* packed){
    for (int r=0;r<rows;r++){
        float x[32]={};
        auto v=vectors+512LL*rank[r];
        auto q=queries+512*((r/35)%1024);
        for(int j=0;j<512;j++){
            float d=v[j]-q[j];
            x[j%32]=std::fma(d,d,x[j%32]);
        }
        for(int delta=16;delta;delta>>=1)for(int j=0;j<delta;j++)x[j]+=x[j+delta];
        std::memcpy(packed+r,x,sizeof(float));
    }
}
