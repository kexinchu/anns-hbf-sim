import cupy as cp
SRC=r'''
#include <cuda_bf16.h>
#include <cub/block/block_radix_sort.cuh>
__device__ unsigned long long key(float v,int i){unsigned b=__float_as_uint(v);b=(b&0x80000000u)?~b:(b^0x80000000u);return ((unsigned long long)b<<32)|(unsigned)i;}
extern "C" __global__ void select10(const float* ds,int* out){
 typedef cub::BlockRadixSort<unsigned long long,256,4> Sort;
 __shared__ typename Sort::TempStorage temp;
 unsigned long long v[4];int t=threadIdx.x,r=blockIdx.x;
 #pragma unroll
 for(int j=0;j<4;j++)v[j]=key(ds[r*1024+t*4+j],t*4+j);
 Sort(temp).Sort(v);
 #pragma unroll
 for(int j=0;j<4;j++)if(t*4+j<10)out[r*10+t*4+j]=(int)(unsigned)v[j];
}
'''
for fmt,typ,ld in [('fp32','float','x'),('bf16','__nv_bfloat16','__bfloat162float(x)')]:
 def read(expr):return ld.replace('x',expr)
 for layout in ['aos','soa']:
  addr='((size_t)r*1024+i)*200+j' if layout=='aos' else '((size_t)r*200+j)*1024+i'
  SRC+=f'''
extern "C" __global__ void scalar_{fmt}_{layout}(const {typ}* X,const float* q,float* ds){{
 __shared__ float qs[200];int t=threadIdx.x,r=blockIdx.y,i=blockIdx.x*256+t;
 if(t<200)qs[t]=q[r*200+t];__syncthreads();float s=0;
 for(int j=0;j<200;j++)s=fmaf({read('X['+addr+']')},qs[j],s);
 ds[r*1024+i]=-s;
}}
'''
 SRC+=f'''
extern "C" __global__ void warp_{fmt}(const {typ}* X,const float* q,float* ds){{
 int lane=threadIdx.x%32,r=blockIdx.y,i=blockIdx.x*8+threadIdx.x/32;float s=0;
 for(int j=lane;j<200;j+=32)s=fmaf({read('X[((size_t)r*1024+i)*200+j]')},q[r*200+j],s);
 for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);
 if(lane==0)ds[r*1024+i]=-s;
}}
extern "C" __global__ void fused_{fmt}(const {typ}* X,const float* q,int* out){{
 typedef cub::BlockRadixSort<unsigned long long,256,4> Sort;
 __shared__ typename Sort::TempStorage temp;__shared__ float ds[1024];__shared__ float qs[200];
 int t=threadIdx.x,r=blockIdx.x,lane=t%32,w=t/32;if(t<200)qs[t]=q[r*200+t];__syncthreads();
 for(int i=w;i<1024;i+=8){{float s=0;for(int j=lane;j<200;j+=32)s=fmaf({read('X[((size_t)r*1024+i)*200+j]')},qs[j],s);for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);if(lane==0)ds[i]=-s;}}
 __syncthreads();unsigned long long v[4];
 #pragma unroll
 for(int j=0;j<4;j++)v[j]=key(ds[t*4+j],t*4+j);
 Sort(temp).Sort(v);
 #pragma unroll
 for(int j=0;j<4;j++)if(t*4+j<10)out[r*10+t*4+j]=(int)(unsigned)v[j];
}}
'''
for fmt,typ,ld in [('fp32','float','x'),('bf16','__nv_bfloat16','__bfloat162float(x)')]:
 for tile in (64,128,256):
  load=ld.replace('x','X[((size_t)r*1024+base+i)*200+j]')
  SRC+=f'''
extern "C" __global__ void tiled_{fmt}_{tile}(const {typ}* X,const float* q,float* partial,int* positions){{
 typedef cub::BlockRadixSort<unsigned long long,128,2> Sort;__shared__ typename Sort::TempStorage temp;__shared__ float ds[256],qs[200];
 int t=threadIdx.x,r=blockIdx.y,base=blockIdx.x*{tile},l=t%32,w=t/32;
 for(int j=t;j<200;j+=128)qs[j]=q[r*200+j];__syncthreads();
 for(int i=w;i<{tile};i+=4){{float s=0;for(int j=l;j<200;j+=32)s=fmaf({load},qs[j],s);for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);if(l==0)ds[i]=-s;}}
 __syncthreads();unsigned long long v[2];for(int j=0;j<2;j++)v[j]=key(t*2+j<{tile}?ds[t*2+j]:1.0f/0.0f,t*2+j);Sort(temp).Sort(v);
 for(int j=0;j<2;j++)if(t*2+j<10){{int i=(unsigned)v[j];int dst=(r*(1024/{tile})+blockIdx.x)*10+t*2+j;partial[dst]=ds[i];positions[dst]=base+i;}}
}}
'''
SRC+=r'''
extern "C" __global__ void merge_parts(const float* ds,const int* positions,int* out,int n){
 typedef cub::BlockRadixSort<unsigned long long,128,2> Sort;__shared__ typename Sort::TempStorage temp;
 unsigned long long v[2];int t=threadIdx.x,r=blockIdx.x;
 for(int j=0;j<2;j++){int i=t*2+j;v[j]=key(i<n?ds[r*n+i]:1.0f/0.0f,i<n?positions[r*n+i]:2147483647);}
 Sort(temp).Sort(v);for(int j=0;j<2;j++)if(t*2+j<10)out[r*10+t*2+j]=(int)(unsigned)v[j];
}
'''
def module():return cp.RawModule(code=SRC,options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'))
