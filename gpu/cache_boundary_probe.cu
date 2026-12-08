extern "C" __device__ unsigned long long gt(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
extern "C" __global__ void boundary(const float*x,const unsigned*ids,int n,int policy,unsigned long long*out,float*checks){
 extern __shared__ float tile[];__shared__ unsigned local[128];__shared__ unsigned long long t,g;
 int lane=threadIdx.x;for(int i=lane;i<128;i+=blockDim.x)local[i]=ids[i];__syncthreads();
 for(int pass=0;pass<2;pass++){
  if(lane==0){unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));out[pass*4+2]=sm;g=gt();t=clock64();}__syncthreads();
  for(int k=lane;k<n*128;k+=blockDim.x){const float*p=x+(unsigned long long)local[k/128]*128+k%128;float v;
   if(policy==1)asm volatile("ld.global.ca.f32 %0, [%1];":"=f"(v):"l"(p):"memory");
   else if(policy==2)asm volatile("ld.global.cg.f32 %0, [%1];":"=f"(v):"l"(p):"memory");
   else v=*p;
   tile[(k/128)*129+k%128]=v;
  }
  __syncthreads();if(lane==0){out[pass*4]=clock64()-t;out[pass*4+1]=gt()-g;}
  float sum=0;for(int k=lane;k<n*128;k+=blockDim.x)sum+=tile[(k/128)*129+k%128];checks[pass*256+lane]=sum;__syncthreads();
 }
 if(lane==0){unsigned long long g0=gt(),c0=clock64(),c1;do{c1=clock64();}while(c1-c0<(1ull<<20));out[8]=c1-c0;out[9]=gt()-g0;}
}
