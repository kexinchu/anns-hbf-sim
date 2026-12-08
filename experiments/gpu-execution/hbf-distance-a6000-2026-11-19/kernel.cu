
#include <cuda_bf16.h>
#include <cuda_fp8.h>
extern "C" __global__ void encode(const float* x, __nv_bfloat16* b, __nv_fp8_e4m3* f, int n) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ b[i]=__float2bfloat16(x[i]); f[i]=__nv_fp8_e4m3(x[i]); }
}

extern "C" __global__ void l2_fp32(const float* __restrict__ X, const float* __restrict__ q,
                                    float* __restrict__ out, int K) {
  __shared__ float qs[96];
  if(threadIdx.x<96) qs[threadIdx.x]=q[blockIdx.y*96+threadIdx.x];
  __syncthreads();
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=K) return;
  const float* x=X+((size_t)blockIdx.y*K+i)*96;
  float s=0.f;
  #pragma unroll
  for(int d=0;d<96;++d){float diff=x[d]-qs[d];s=fmaf(diff,diff,s);}
  out[(size_t)blockIdx.y*K+i]=s;
}

extern "C" __global__ void l2_bf16(const __nv_bfloat16* __restrict__ X, const float* __restrict__ q,
                                    float* __restrict__ out, int K) {
  __shared__ float qs[96];
  if(threadIdx.x<96) qs[threadIdx.x]=q[blockIdx.y*96+threadIdx.x];
  __syncthreads();
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=K) return;
  const __nv_bfloat16* x=X+((size_t)blockIdx.y*K+i)*96;
  float s=0.f;
  #pragma unroll
  for(int d=0;d<96;++d){float diff=__bfloat162float(x[d])-qs[d];s=fmaf(diff,diff,s);}
  out[(size_t)blockIdx.y*K+i]=s;
}

extern "C" __global__ void l2_fp8(const __nv_fp8_e4m3* __restrict__ X, const float* __restrict__ q,
                                    float* __restrict__ out, int K) {
  __shared__ float qs[96];
  if(threadIdx.x<96) qs[threadIdx.x]=q[blockIdx.y*96+threadIdx.x];
  __syncthreads();
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=K) return;
  const __nv_fp8_e4m3* x=X+((size_t)blockIdx.y*K+i)*96;
  float s=0.f;
  #pragma unroll
  for(int d=0;d<96;++d){float diff=float(x[d])-qs[d];s=fmaf(diff,diff,s);}
  out[(size_t)blockIdx.y*K+i]=s;
}
