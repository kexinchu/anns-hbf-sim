#include <cub/block/block_radix_sort.cuh>
extern "C" __global__ void score_warp(const float* x,const float* q,const unsigned* qi,const unsigned* slots,float* out,int n){
 int w=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;if(w>=n)return;float s=0;
 for(int j=l;j<200;j+=32)s+=x[w*264+j]*q[qi[w]*200+j];
 for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);if(l==0)out[slots[w]]=s;
}
extern "C" __global__ void score_thread(const float* x,const float* q,const unsigned* qi,const unsigned* slots,float* out,int n){
 int v=blockIdx.x*blockDim.x+threadIdx.x;if(v>=n)return;float s=0;for(int j=0;j<200;j++)s+=x[v*264+j]*q[qi[v]*200+j];out[slots[v]]=s;
}
extern "C" __global__ void bitonic(const float* in,const unsigned* input_ids,const unsigned* slots,unsigned* out,int n,int k,int power){
 extern __shared__ float a[];unsigned* ids=(unsigned*)(a+power);
 for(int i=threadIdx.x;i<power;i+=blockDim.x){a[i]=i<n?in[slots[i]]:-__int_as_float(0x7f800000);ids[i]=i<n?input_ids[i]:0xffffffffu;}__syncthreads();
 for(int p=2;p<=power;p*=2)for(int j=p/2;j;j/=2){for(int i=threadIdx.x;i<power;i+=blockDim.x){int b=i^j;if(b>i){bool greater=a[i]>a[b]||(a[i]==a[b]&&ids[i]<ids[b]);bool want=(i&p)==0;if(greater!=want){float f=a[i];a[i]=a[b];a[b]=f;unsigned u=ids[i];ids[i]=ids[b];ids[b]=u;}}}__syncthreads();}
 for(int i=threadIdx.x;i<k;i+=blockDim.x)out[i]=ids[i];
}
__device__ unsigned long long pack(float value,unsigned id){if(value==0)value=0.0f;unsigned b=__float_as_uint(value);unsigned ordered=b^((b&0x80000000u)?0xffffffffu:0x80000000u);return ((unsigned long long)(~ordered)<<32)|id;}
template<int THREADS,int ITEMS> __device__ void radix_body(const float* in,const unsigned* ids,const unsigned* slots,unsigned* out,int n,int k){
 typedef cub::BlockRadixSort<unsigned long long,THREADS,ITEMS> Sort;
 __shared__ typename Sort::TempStorage temp;
 unsigned long long keys[ITEMS];
 #pragma unroll
 for(int j=0;j<ITEMS;j++){int i=threadIdx.x*ITEMS+j;keys[j]=i<n?pack(in[slots[i]],ids[i]):0xffffffffffffffffull;}
 Sort(temp).SortBlockedToStriped(keys);
 #pragma unroll
 for(int j=0;j<ITEMS;j++){int i=j*THREADS+threadIdx.x;if(i<k)out[i]=(unsigned)keys[j];}
}
#define RADIX(T,I) extern "C" __global__ void radix_##T##_##I(const float* in,const unsigned* ids,const unsigned* slots,unsigned* out,int n,int k){radix_body<T,I>(in,ids,slots,out,n,k);}
RADIX(128,1) RADIX(128,2) RADIX(128,4) RADIX(128,8) RADIX(128,16) RADIX(128,32)
RADIX(256,1) RADIX(256,2) RADIX(256,4) RADIX(256,8) RADIX(256,16)
