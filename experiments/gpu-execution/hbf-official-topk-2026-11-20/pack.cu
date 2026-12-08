#include <cuda_runtime.h>
#include <math_constants.h>
using LL=long long;
struct Args {const float *x,*q;float *scores,*vals;LL *out;const LL *sizes,*off,*ids,*tasks,*pd,*qp,*sp;const int *count,*pairs,*ms,*ns;int B;};
template<bool Unpack> __global__ void layout(Args a,float*matrix,const int*idx){int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}int l=lo,nt=(a.sizes[l]+1023)/1024,local=task-a.tasks[l],qr=local/nt*4+threadIdx.x/32,nb=local%nt*1024,lane=threadIdx.x%32;if(qr>=a.count[l])return;int p=a.pairs[l*a.B+qr];LL row=a.pd[p]+nb/1024;
 if constexpr(!Unpack){for(int j=lane;j<1024;j+=32)matrix[row*1024+j]=nb+j<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+j]:-CUDART_INF_F;}
 else if(lane<10){int j=idx[row*10+lane];a.out[row*10+lane]=j>=0&&nb+j<a.sizes[l]?a.ids[a.off[l]+nb+j]:-1;}
}
extern "C" int layout_launch(int unpack,int nt,Args*a,float*matrix,int*idx,void*st){if(unpack)layout<true><<<nt,128,0,(cudaStream_t)st>>>(*a,matrix,idx);else layout<false><<<nt,128,0,(cudaStream_t)st>>>(*a,matrix,idx);return cudaGetLastError();}
