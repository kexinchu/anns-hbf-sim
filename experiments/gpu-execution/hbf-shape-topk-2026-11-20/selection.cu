#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>
using LL=long long;
struct Args {const float *x,*q;float *scores,*vals;LL *out;const LL *sizes,*off,*ids,*tasks,*pd,*qp,*sp;const int *count,*pairs,*ms,*ns;int B;};
__device__ unsigned key(float v){if(v==0.f)v=0.f;unsigned u=__float_as_uint(v);return u^((u>>31)?0xffffffffu:0x80000000u);}
__device__ float value(unsigned u){return __uint_as_float(u^((u>>31)?0x80000000u:0xffffffffu));}
template<int MODE> __global__ void cached_select(Args a){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}
 int l=lo,nt=(a.sizes[l]+1023)/1024,local=task-a.tasks[l],qr=(local/nt)*4+threadIdx.x/32,nb=(local%nt)*1024,lane=threadIdx.x%32;
 if(qr>=a.count[l])return;
 unsigned v[32],mx[4];int mi[4];
 #pragma unroll
 for(int j=0;j<32;j++)v[j]=key(nb+lane+j*32<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+j*32]:-CUDART_INF_F);
 #pragma unroll
 for(int g=0;g<4;g++){mx[g]=0;mi[g]=2147483647;
  #pragma unroll
  for(int j=0;j<8;j++){int i=g*8+j;if(v[i]>mx[g]||(v[i]==mx[g]&&i<mi[g])){mx[g]=v[i];mi[g]=i;}}
 }
 int pair=a.pairs[l*a.B+qr];LL dest=(a.pd[pair]+nb/1024)*10;
 for(int k=0;k<10;k++){
  unsigned best=0;int bi=2147483647;
  #pragma unroll
  for(int g=0;g<4;g++){int i=mi[g]*32+lane;if(mx[g]>best||(mx[g]==best&&i<bi)){best=mx[g];bi=i;}}
  unsigned all=__reduce_max_sync(0xffffffff,best);int winner=__reduce_min_sync(0xffffffff,best==all?bi:2147483647);
  if(lane==0){a.vals[dest+k]=value(all);a.out[dest+k]=nb+winner<a.sizes[l]?a.ids[a.off[l]+nb+winner]:-1;}
  int jwin=winner/32;
  if(k<9 && lane==winner%32){
   #pragma unroll
   for(int j=0;j<32;j++)if(j==jwin)v[j]=0;
   #pragma unroll
   for(int g=0;g<4;g++)if(jwin/8==g){mx[g]=0;mi[g]=2147483647;
    #pragma unroll
    for(int j=0;j<8;j++){int i=g*8+j;if(v[i]>mx[g]||(v[i]==mx[g]&&i<mi[g])){mx[g]=v[i];mi[g]=i;}}
   }
  }
 }
}
template<int THREADS> __global__ void cub_select(Args a){
 constexpr int ITEMS=1024/THREADS;using Sort=cub::BlockRadixSort<float,THREADS,ITEMS,int>;__shared__ typename Sort::TempStorage tmp;
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}
 int l=lo,nt=(a.sizes[l]+1023)/1024,local=task-a.tasks[l],qr=local/nt,nb=(local%nt)*1024;
 float v[ITEMS];int ix[ITEMS];
 #pragma unroll
 for(int j=0;j<ITEMS;j++){int i=threadIdx.x*ITEMS+j;ix[j]=i;v[j]=nb+i<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+i]:-CUDART_INF_F;}
 Sort(tmp).SortDescendingBlockedToStriped(v,ix);
 if(threadIdx.x<10){int i=ix[0];int pair=a.pairs[l*a.B+qr];LL dest=(a.pd[pair]+nb/1024)*10+threadIdx.x;a.vals[dest]=v[0];a.out[dest]=nb+i<a.sizes[l]?a.ids[a.off[l]+nb+i]:-1;}
}
__global__ void reduce_select(Args a){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}
 int l=lo,nt=(a.sizes[l]+1023)/1024,local=task-a.tasks[l],qr=(local/nt)*4+threadIdx.x/32,nb=(local%nt)*1024,lane=threadIdx.x%32;
 if(qr>=a.count[l])return;
 unsigned v[32];
 #pragma unroll
 for(int j=0;j<32;j++)v[j]=key(nb+lane+j*32<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+j*32]:-CUDART_INF_F);
 int pair=a.pairs[l*a.B+qr];LL dest=(a.pd[pair]+nb/1024)*10;
 for(int k=0;k<10;k++){
  unsigned best=0;int bi=2147483647;
  #pragma unroll
  for(int j=0;j<32;j++)if(v[j]>best){best=v[j];bi=j*32+lane;}
  unsigned all=__reduce_max_sync(0xffffffff,best);int winner=__reduce_min_sync(0xffffffff,best==all?bi:2147483647);
  if(lane==0){a.vals[dest+k]=value(all);a.out[dest+k]=nb+winner<a.sizes[l]?a.ids[a.off[l]+nb+winner]:-1;}
  #pragma unroll
  for(int j=0;j<32;j++)if(j*32+lane==winner)v[j]=0;
 }
}
extern "C" int select_new(int mode,int nt,Args*a,void*st){if(mode==0)cached_select<0><<<nt,128,0,(cudaStream_t)st>>>(*a);else if(mode==1)cub_select<128><<<nt,128,0,(cudaStream_t)st>>>(*a);else if(mode==2)cub_select<256><<<nt,256,0,(cudaStream_t)st>>>(*a);else reduce_select<<<nt,128,0,(cudaStream_t)st>>>(*a);return cudaGetLastError();}
