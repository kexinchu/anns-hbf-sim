
// Same FP32 multiply/add and warp reduction order in both kernels.
extern "C" __global__ void score_warp(const float* x,const float* q,const unsigned* ids,const unsigned* rows,float* out,int n){
 int v=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;if(v>=n)return;unsigned id=ids[v];float s=0;
 for(int j=l;j<200;j+=32)s+=x[(unsigned long long)rows[id]*264+j]*q[j];
 for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);if(l==0)out[id]=s;
}
extern "C" __global__ void score_cta(const float* x,const float* q,const unsigned* ids,const unsigned* rows,float* out,int n){
 int v=blockIdx.x;if(v>=n)return;unsigned id=ids[v];__shared__ float products[224];
 for(int j=threadIdx.x;j<224;j+=blockDim.x)products[j]=j<200?x[(unsigned long long)rows[id]*264+j]*q[j]:0;
 __syncthreads();if(threadIdx.x<32){int l=threadIdx.x;float s=0;for(int j=l;j<200;j+=32)s+=products[j];
 for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);if(l==0)out[id]=s;}
}
