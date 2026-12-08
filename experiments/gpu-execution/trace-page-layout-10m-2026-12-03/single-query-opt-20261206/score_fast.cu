
// Same FP32 multiply/add and warp reduction order in both kernels.
extern "C" __global__ void score_warp(const float* x,const float* q,const unsigned* ids,const unsigned* rows,float* out,int n){
 int v=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;if(v>=n)return;unsigned id=ids[v];float s=0;
 for(int j=l;j<200;j+=32)s+=x[(unsigned long long)rows[id]*264+j]*q[j];
 for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);if(l==0)out[id]=s;
}

// Conventional block reduction. FP32 order differs; full path/recall gate required.
extern "C" __global__ void score_cta(const float* x,const float* q,const unsigned* ids,const unsigned* rows,float* out,int n){
 int v=blockIdx.x;if(v>=n)return;unsigned id=ids[v];int lane=threadIdx.x%32,warp=threadIdx.x/32;float sum=0;
 for(int j=threadIdx.x;j<200;j+=blockDim.x)sum+=x[(unsigned long long)rows[id]*264+j]*q[j];
 for(int k=16;k;k/=2)sum+=__shfl_down_sync(0xffffffff,sum,k);
 __shared__ float partial[8];if(lane==0)partial[warp]=sum;__syncthreads();
 if(warp==0){sum=lane<blockDim.x/32?partial[lane]:0;
 for(int k=16;k;k/=2)sum+=__shfl_down_sync(0xffffffff,sum,k);if(lane==0)out[id]=sum;}
}
