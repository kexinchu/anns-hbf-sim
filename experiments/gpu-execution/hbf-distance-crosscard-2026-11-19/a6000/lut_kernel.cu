extern "C" __global__ void l2_fp8_lut(const unsigned char* __restrict__ X, const float* __restrict__ q,
                                    float* __restrict__ out, int K, const float* lut) {
  __shared__ float qs[96]; __shared__ float table[256]; table[threadIdx.x]=lut[threadIdx.x];
  if(threadIdx.x<96) qs[threadIdx.x]=q[blockIdx.y*96+threadIdx.x];
  __syncthreads();
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=K) return;
  const unsigned char* x=X+((size_t)blockIdx.y*K+i)*96;
  float s=0.f;
  #pragma unroll
  for(int d=0;d<96;++d){float diff=table[x[d]]-qs[d];s=fmaf(diff,diff,s);}
  out[(size_t)blockIdx.y*K+i]=s;
}
