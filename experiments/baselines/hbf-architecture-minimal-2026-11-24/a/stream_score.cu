#include <cuda_runtime.h>
typedef long long int64_t;
extern "C" __global__ void score_cached(const float* cache,const int* map,const int64_t* ids,const float* queries,float* distances,int count,int R){
 int i=blockIdx.x;if(i>=count)return;int64_t id=ids[i];int slot=map[id/2];if(slot<0)return;
 const float* x=cache+((int64_t)slot*2+id%2)*512;const float* q=queries+(int64_t)(i/R)*512;
 float v=0;for(int j=threadIdx.x;j<512;j+=128){float z=x[j]-q[j];v=fmaf(z,z,v);}
 for(int off=16;off;off>>=1)v+=__shfl_down_sync(0xffffffff,v,off);
 __shared__ float sums[4];if((threadIdx.x&31)==0)sums[threadIdx.x>>5]=v;__syncthreads();if(threadIdx.x==0)distances[i]=(sums[0]+sums[1])+(sums[2]+sums[3]);
}
extern "C" __global__ void score_arrival(const float* pages,const int64_t* src,const int64_t* dst,const float* queries,float* distances,int count,int R){
 int k=blockIdx.x;if(k>=count)return;int64_t i=dst[k];const float* x=pages+src[k]*512;const float* q=queries+(i/R)*512;
 float v=0;for(int j=threadIdx.x;j<512;j+=128){float z=x[j]-q[j];v=fmaf(z,z,v);}
 for(int off=16;off;off>>=1)v+=__shfl_down_sync(0xffffffff,v,off);
 __shared__ float sums[4];if((threadIdx.x&31)==0)sums[threadIdx.x>>5]=v;__syncthreads();if(threadIdx.x==0)distances[i]=(sums[0]+sums[1])+(sums[2]+sums[3]);
}
extern "C" __global__ void select10(const float* distances,const int64_t* ids,int64_t* out,float* od,int R){
 int q=blockIdx.x;extern __shared__ float sd[];__shared__ float wd[8];__shared__ int wi[8];
 for(int i=threadIdx.x;i<R;i+=256)sd[i]=distances[(int64_t)q*R+i];__syncthreads();
 for(int k=0;k<10;k++){
 float v=__int_as_float(0x7f800000);int bi=-1;
 for(int i=threadIdx.x;i<R;i+=256)if(sd[i]<v||(sd[i]==v&&(bi<0||ids[(int64_t)q*R+i]<ids[(int64_t)q*R+bi]))){v=sd[i];bi=i;}
 for(int off=16;off;off>>=1){float ov=__shfl_down_sync(0xffffffff,v,off);int oi=__shfl_down_sync(0xffffffff,bi,off);if((threadIdx.x&31)+off<32&&oi>=0&&(ov<v||(ov==v&&(bi<0||ids[(int64_t)q*R+oi]<ids[(int64_t)q*R+bi])))){v=ov;bi=oi;}}
 if((threadIdx.x&31)==0){wd[threadIdx.x>>5]=v;wi[threadIdx.x>>5]=bi;}__syncthreads();
 if(threadIdx.x==0){v=__int_as_float(0x7f800000);bi=-1;for(int w=0;w<8;w++){int oi=wi[w];if(oi>=0&&(wd[w]<v||(wd[w]==v&&(bi<0||ids[(int64_t)q*R+oi]<ids[(int64_t)q*R+bi])))){v=wd[w];bi=oi;}}out[(int64_t)q*10+k]=ids[(int64_t)q*R+bi];od[(int64_t)q*10+k]=v;sd[bi]=__int_as_float(0x7f800000);}__syncthreads();
 }
}
