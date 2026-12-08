extern "C" __device__ unsigned long long timer(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
extern "C" __global__ void payload(const float*x,const unsigned*ids,int n,int mode,unsigned long long*out,float*checksum){
 extern __shared__ float tile[];
 __shared__ unsigned local[128];__shared__ unsigned long long begin,cycle_begin;
 int lane=threadIdx.x;
 if(lane==0){unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));out[4]=sm;}
 for(int i=lane;i<128;i+=blockDim.x)local[i]=ids[i];
 __syncthreads();
 if(lane==0){begin=timer();cycle_begin=clock64();}__syncthreads();
 for(int k=lane;k<n*128;k+=blockDim.x){
  float v=0;
  if(mode==0)v=x[(unsigned long long)local[k/128]*128+k%128];
  tile[(k/128)*129+k%128]=v;
 }
 __syncthreads();
 if(lane==0){out[1]=clock64()-cycle_begin;out[0]=timer()-begin;}
 // Observable use prevents elimination of global loads or shared stores.
 float sum=0;for(int k=lane;k<n*128;k+=blockDim.x)sum+=tile[(k/128)*129+k%128];checksum[lane]=sum;
 __syncthreads();
 // Per-invocation clock conversion over a long interval, outside measured payload.
 if(lane==0){unsigned long long g0=timer(),c0=clock64(),c1;do{c1=clock64();}while(c1-c0<(1ull<<20));out[2]=c1-c0;out[3]=timer()-g0;}
}
extern "C" __global__ void evict(const float*x,float*out,int n){
 float s=0;for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x)s+=x[k];out[blockIdx.x*blockDim.x+threadIdx.x]=s;
}
