#include <cuda_fp16.h>
// One block reuses the same 256 FP32 pivots for many short subvectors.
// Each warp scores all 256 codes for one corpus vector before writing its byte.
extern "C" __global__ void encode(const half* raw,const float4* pivots,
                                  unsigned char* codes,const int* offsets,int chunks,int rows){
    const int chunk=blockIdx.x, tile=blockIdx.y;
    __shared__ float4 codebook[256];
    codebook[threadIdx.x]=pivots[chunk*256+threadIdx.x];
    __syncthreads();
    int lane=threadIdx.x%32;
    for (int row=tile*128+threadIdx.x/32; row<rows && row<(tile+1)*128; row+=8) {
        int dim=offsets[chunk+1]-offsets[chunk];
        const half* v=raw+(size_t)row*512+offsets[chunk];
        const float x=__half2float(v[0]), y=__half2float(v[1]), z=dim>2 ? __half2float(v[2]) : 0, w=dim>3 ? __half2float(v[3]) : 0;
        float best=3.4028235e38f;
        int selected=0;
        #pragma unroll
        for(int j=lane;j<256;j+=32) {
            float4 c=codebook[j];
            float dx=x-c.x,dy=y-c.y,dz=z-c.z,dw=w-c.w;
            float score=fmaf(dx,dx,fmaf(dy,dy,fmaf(dz,dz,dw*dw)));
            if(score<best){best=score; selected=j;}
        }
        for(int step=16;step;step/=2){
            float alt=__shfl_down_sync(0xffffffff,best,step);
            int id=__shfl_down_sync(0xffffffff,selected,step);
            if(alt<best || (alt==best && id<selected)){best=alt;selected=id;}
        }
        if(!lane) codes[(size_t)row*chunks+chunk]=(unsigned char)selected;
    }
}
