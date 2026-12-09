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

 unsigned v0=key(nb+lane+0<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+0]:-CUDART_INF_F);
 unsigned v1=key(nb+lane+32<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+32]:-CUDART_INF_F);
 unsigned v2=key(nb+lane+64<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+64]:-CUDART_INF_F);
 unsigned v3=key(nb+lane+96<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+96]:-CUDART_INF_F);
 unsigned v4=key(nb+lane+128<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+128]:-CUDART_INF_F);
 unsigned v5=key(nb+lane+160<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+160]:-CUDART_INF_F);
 unsigned v6=key(nb+lane+192<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+192]:-CUDART_INF_F);
 unsigned v7=key(nb+lane+224<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+224]:-CUDART_INF_F);
 unsigned v8=key(nb+lane+256<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+256]:-CUDART_INF_F);
 unsigned v9=key(nb+lane+288<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+288]:-CUDART_INF_F);
 unsigned v10=key(nb+lane+320<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+320]:-CUDART_INF_F);
 unsigned v11=key(nb+lane+352<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+352]:-CUDART_INF_F);
 unsigned v12=key(nb+lane+384<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+384]:-CUDART_INF_F);
 unsigned v13=key(nb+lane+416<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+416]:-CUDART_INF_F);
 unsigned v14=key(nb+lane+448<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+448]:-CUDART_INF_F);
 unsigned v15=key(nb+lane+480<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+480]:-CUDART_INF_F);
 unsigned v16=key(nb+lane+512<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+512]:-CUDART_INF_F);
 unsigned v17=key(nb+lane+544<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+544]:-CUDART_INF_F);
 unsigned v18=key(nb+lane+576<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+576]:-CUDART_INF_F);
 unsigned v19=key(nb+lane+608<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+608]:-CUDART_INF_F);
 unsigned v20=key(nb+lane+640<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+640]:-CUDART_INF_F);
 unsigned v21=key(nb+lane+672<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+672]:-CUDART_INF_F);
 unsigned v22=key(nb+lane+704<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+704]:-CUDART_INF_F);
 unsigned v23=key(nb+lane+736<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+736]:-CUDART_INF_F);
 unsigned v24=key(nb+lane+768<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+768]:-CUDART_INF_F);
 unsigned v25=key(nb+lane+800<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+800]:-CUDART_INF_F);
 unsigned v26=key(nb+lane+832<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+832]:-CUDART_INF_F);
 unsigned v27=key(nb+lane+864<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+864]:-CUDART_INF_F);
 unsigned v28=key(nb+lane+896<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+896]:-CUDART_INF_F);
 unsigned v29=key(nb+lane+928<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+928]:-CUDART_INF_F);
 unsigned v30=key(nb+lane+960<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+960]:-CUDART_INF_F);
 unsigned v31=key(nb+lane+992<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+992]:-CUDART_INF_F);
 unsigned m0=v0;int i0=0;
 if(v1>m0){m0=v1;i0=1;}
 if(v2>m0){m0=v2;i0=2;}
 if(v3>m0){m0=v3;i0=3;}
 if(v4>m0){m0=v4;i0=4;}
 if(v5>m0){m0=v5;i0=5;}
 if(v6>m0){m0=v6;i0=6;}
 if(v7>m0){m0=v7;i0=7;}
 unsigned m1=v8;int i1=8;
 if(v9>m1){m1=v9;i1=9;}
 if(v10>m1){m1=v10;i1=10;}
 if(v11>m1){m1=v11;i1=11;}
 if(v12>m1){m1=v12;i1=12;}
 if(v13>m1){m1=v13;i1=13;}
 if(v14>m1){m1=v14;i1=14;}
 if(v15>m1){m1=v15;i1=15;}
 unsigned m2=v16;int i2=16;
 if(v17>m2){m2=v17;i2=17;}
 if(v18>m2){m2=v18;i2=18;}
 if(v19>m2){m2=v19;i2=19;}
 if(v20>m2){m2=v20;i2=20;}
 if(v21>m2){m2=v21;i2=21;}
 if(v22>m2){m2=v22;i2=22;}
 if(v23>m2){m2=v23;i2=23;}
 unsigned m3=v24;int i3=24;
 if(v25>m3){m3=v25;i3=25;}
 if(v26>m3){m3=v26;i3=26;}
 if(v27>m3){m3=v27;i3=27;}
 if(v28>m3){m3=v28;i3=28;}
 if(v29>m3){m3=v29;i3=29;}
 if(v30>m3){m3=v30;i3=30;}
 if(v31>m3){m3=v31;i3=31;}
int pair=a.pairs[l*a.B+qr];LL dest=(a.pd[pair]+nb/1024)*10;for(int k=0;k<10;k++){unsigned best=m0;int bi=i0*32+lane;
if(m1>best){best=m1;bi=i1*32+lane;}
if(m2>best){best=m2;bi=i2*32+lane;}
if(m3>best){best=m3;bi=i3*32+lane;}
unsigned all=__reduce_max_sync(0xffffffff,best);int winner=__reduce_min_sync(0xffffffff,best==all?bi:2147483647);if(lane==0){a.vals[dest+k]=value(all);a.out[dest+k]=nb+winner<a.sizes[l]?a.ids[a.off[l]+nb+winner]:-1;} if(k<9 && lane==winner%32){int jwin=winner/32;
if(jwin/8==0){
if(jwin==0)v0=0;
if(jwin==1)v1=0;
if(jwin==2)v2=0;
if(jwin==3)v3=0;
if(jwin==4)v4=0;
if(jwin==5)v5=0;
if(jwin==6)v6=0;
if(jwin==7)v7=0;
m0=v0;i0=0;
if(v1>m0){m0=v1;i0=1;}
if(v2>m0){m0=v2;i0=2;}
if(v3>m0){m0=v3;i0=3;}
if(v4>m0){m0=v4;i0=4;}
if(v5>m0){m0=v5;i0=5;}
if(v6>m0){m0=v6;i0=6;}
if(v7>m0){m0=v7;i0=7;}
}
if(jwin/8==1){
if(jwin==8)v8=0;
if(jwin==9)v9=0;
if(jwin==10)v10=0;
if(jwin==11)v11=0;
if(jwin==12)v12=0;
if(jwin==13)v13=0;
if(jwin==14)v14=0;
if(jwin==15)v15=0;
m1=v8;i1=8;
if(v9>m1){m1=v9;i1=9;}
if(v10>m1){m1=v10;i1=10;}
if(v11>m1){m1=v11;i1=11;}
if(v12>m1){m1=v12;i1=12;}
if(v13>m1){m1=v13;i1=13;}
if(v14>m1){m1=v14;i1=14;}
if(v15>m1){m1=v15;i1=15;}
}
if(jwin/8==2){
if(jwin==16)v16=0;
if(jwin==17)v17=0;
if(jwin==18)v18=0;
if(jwin==19)v19=0;
if(jwin==20)v20=0;
if(jwin==21)v21=0;
if(jwin==22)v22=0;
if(jwin==23)v23=0;
m2=v16;i2=16;
if(v17>m2){m2=v17;i2=17;}
if(v18>m2){m2=v18;i2=18;}
if(v19>m2){m2=v19;i2=19;}
if(v20>m2){m2=v20;i2=20;}
if(v21>m2){m2=v21;i2=21;}
if(v22>m2){m2=v22;i2=22;}
if(v23>m2){m2=v23;i2=23;}
}
if(jwin/8==3){
if(jwin==24)v24=0;
if(jwin==25)v25=0;
if(jwin==26)v26=0;
if(jwin==27)v27=0;
if(jwin==28)v28=0;
if(jwin==29)v29=0;
if(jwin==30)v30=0;
if(jwin==31)v31=0;
m3=v24;i3=24;
if(v25>m3){m3=v25;i3=25;}
if(v26>m3){m3=v26;i3=26;}
if(v27>m3){m3=v27;i3=27;}
if(v28>m3){m3=v28;i3=28;}
if(v29>m3){m3=v29;i3=29;}
if(v30>m3){m3=v30;i3=30;}
if(v31>m3){m3=v31;i3=31;}
}
}}}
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
