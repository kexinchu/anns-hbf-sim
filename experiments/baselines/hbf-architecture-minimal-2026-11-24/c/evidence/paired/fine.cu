#include <cuda_runtime.h>
typedef long long int64_t;
typedef int int32_t;
#define INFINITY (__int_as_float(0x7f800000))
extern "C" __global__ void gather_cached(const float* cache,const int32_t* cache_map,const int64_t* ids,float* fine,int count,int dim){
 int i=blockIdx.x;if(i>=count)return;int64_t id=ids[i];int slot=cache_map[id/2];if(slot<0)return;
 for(int d=threadIdx.x;d<dim;d+=blockDim.x)fine[(int64_t)i*dim+d]=cache[((int64_t)slot*2+id%2)*dim+d];
}
extern "C" __global__ void gather_fine(const float* pages,const int64_t* src_row,const int64_t* dst_row,float* fine,int count,int dim){
 int i=blockIdx.x;if(i>=count)return;
 for(int d=threadIdx.x;d<dim;d+=blockDim.x)fine[dst_row[i]*dim+d]=pages[src_row[i]*dim+d];
}
// One warp per distance; one CTA per query. Direct FP32 squared L2,
// then stable top10 by (distance,global ID), no GEMM/TF32 conversion.
extern "C" __global__ void fine_top10(const float* fine,const float* queries,const int64_t* ids,
 float* all_dist,int64_t* out_id,float* out_dist,int candidates,int dim){
 int q=blockIdx.x,lane=threadIdx.x&31,warp=threadIdx.x>>5;
 extern __shared__ float sdist[];
 __shared__ float wd[8];__shared__ int wi[8];__shared__ int chosen;
 for(int c=warp;c<candidates;c+=8){
  float v=0.0f;
  for(int d=lane;d<dim;d+=32){float z=fine[((int64_t)q*candidates+c)*dim+d]-queries[(int64_t)q*dim+d];v=fmaf(z,z,v);}
  for(int o=16;o;o>>=1)v+=__shfl_down_sync(0xffffffff,v,o);
  if(lane==0){sdist[c]=v;all_dist[(int64_t)q*candidates+c]=v;}
 }
 __syncthreads();
 for(int k=0;k<10;k++){
  float best=INFINITY;int bi=-1;
  for(int c=threadIdx.x;c<candidates;c+=blockDim.x){float v=sdist[c];
   if(v<best||(v==best&&(bi<0||ids[(int64_t)q*candidates+c]<ids[(int64_t)q*candidates+bi]))){best=v;bi=c;}}
  for(int o=16;o;o>>=1){float v=__shfl_down_sync(0xffffffff,best,o);int ci=__shfl_down_sync(0xffffffff,bi,o);
   if(lane+o<32&&ci>=0&&(v<best||(v==best&&(bi<0||ids[(int64_t)q*candidates+ci]<ids[(int64_t)q*candidates+bi])))){best=v;bi=ci;}}
  if(lane==0){wd[warp]=best;wi[warp]=bi;}__syncthreads();
  if(threadIdx.x==0){best=INFINITY;bi=-1;for(int w=0;w<8;w++){int ci=wi[w];float v=wd[w];
   if(ci>=0&&(v<best||(v==best&&(bi<0||ids[(int64_t)q*candidates+ci]<ids[(int64_t)q*candidates+bi])))){best=v;bi=ci;}}
   chosen=bi;out_id[(int64_t)q*10+k]=ids[(int64_t)q*candidates+bi];out_dist[(int64_t)q*10+k]=best;
  }__syncthreads();
  if(threadIdx.x==0)sdist[chosen]=INFINITY;__syncthreads();
 }
}
