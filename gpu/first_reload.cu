__device__ unsigned long long timer(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__device__ unsigned load(const unsigned*p,int policy){unsigned v;if(policy)asm volatile("ld.global.cg.u32 %0, [%1];":"=r"(v):"l"(p):"memory");else asm volatile("ld.global.ca.u32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}
extern "C" __global__ void reload(const unsigned*x,const unsigned*noise,const unsigned*ids,int n,int m,int policy,unsigned long long*out,unsigned long long*checks){
 __shared__ unsigned order[2048];__shared__ unsigned long long start,globalstart;
 int lane=threadIdx.x;for(int k=lane;k<n;k+=32)order[k]=ids[k];__syncthreads();
 for(int pass=0;pass<3;pass++){
  unsigned long long sum=0;
  if(lane==0){globalstart=timer();start=clock64();}__syncthreads();
  #pragma unroll 1
  for(int k=lane;k<n;k+=32)sum+=load(x+(unsigned long long)order[k]*8,policy);
  __syncthreads();if(lane==0){out[pass*2]=clock64()-start;out[pass*2+1]=timer()-globalstart;}
  checks[pass*32+lane]=sum;__syncthreads();
  if(pass==0){sum=0;
   #pragma unroll 1
   for(int k=lane;k<m;k+=32)sum+=load(noise+(unsigned long long)k*8,policy);
   checks[96+lane]=sum;__syncthreads();
  }
 }
 if(lane==0){unsigned long long g0=timer(),c0=clock64(),c1;do{c1=clock64();}while(c1-c0<(1ull<<20));out[6]=c1-c0;out[7]=timer()-g0;unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));out[8]=sm;}
}
