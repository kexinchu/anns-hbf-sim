#include <cuda_runtime.h>
#include <raft/matrix/detail/select_warpsort.cuh>
using LL=long long;
struct Args {const float *x,*q;float *scores,*vals;LL *out;const LL *sizes,*off;const unsigned *ids;const LL *tasks,*pd,*qp,*sp;const int *count,*pairs,*ms,*ns;int B;const float *factors,*cd;long long base;int probes,gs,ng;};
namespace ws=raft::matrix::detail::select::warpsort;
struct MapId {const unsigned* ids;LL off;int n;__device__ LL operator()(int i)const{return i>=0&&i<n?(LL)ids[off+i]:-1LL;}};
__global__ void local32(Args a){int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}int l=lo,qr=(task-a.tasks[l])*4+threadIdx.x/32,lane=threadIdx.x%32;bool valid=qr<a.count[l];int n=a.sizes[l];LL src=a.sp[l]+(LL)qr*n;int qi=valid?a.pairs[a.pd[l]+qr]/a.probes:0;LL dest=((LL)qi*(a.ng+1)+1+l-a.gs)*32;
using Q=ws::warp_sort_distributed<32,false,unsigned,int>;Q queue(32);for(int i=lane;i<((n+31)/32)*32;i+=32)queue.add(valid&&i<n?cub::Traits<float>::TwiddleIn(__float_as_uint(a.scores[src+i])):Q::kDummy,valid&&i<n?i:-1);queue.done();if(valid)queue.store(reinterpret_cast<unsigned*>(a.vals+dest),a.out+dest,cub::Traits<float>::TwiddleOut,MapId{a.ids,a.base+a.off[l],n});}
extern "C" int local_select(int nt,Args*a,void*s){local32<<<nt,128,0,(cudaStream_t)s>>>(*a);return cudaGetLastError();}
