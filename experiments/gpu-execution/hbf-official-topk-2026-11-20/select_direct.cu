#include <cuda_runtime.h>
#include <math_constants.h>
#include <faiss/gpu/utils/Select.cuh>
#include <raft/matrix/detail/select_warpsort.cuh>
using LL=long long;
struct Args {const float *x,*q;float *scores,*vals;LL *out;const LL *sizes,*off,*ids,*tasks,*pd,*qp,*sp;const int *count,*pairs,*ms,*ns;int B;};
namespace ws=raft::matrix::detail::select::warpsort;
struct MapId {const LL* ids;LL off;int nb,n;__device__ LL operator()(int i)const{return i>=0&&nb+i<n?ids[off+nb+i]:-1;}};
template<int MODE,int CAP=32,int TQ=2> __global__ void official_select(Args a,int chunk){
 constexpr int W=(MODE==0?32:CAP),R=128/W;
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}
 int l=lo,n=a.sizes[l],nt=chunk?(n+chunk-1)/chunk:1,local=task-a.tasks[l],qr=(local/nt)*R+threadIdx.x/W,nb=(local%nt)*(chunk?chunk:n),lane=threadIdx.x%W;
 bool valid=qr<a.count[l];int len=min(chunk?chunk:n,n-nb);LL src=a.sp[l]+(LL)qr*a.ns[l]+nb;
 int pair=valid?a.pairs[l*a.B+qr]:0;LL dest=(a.pd[pair]+(chunk?nb/chunk:0))*10;
 if constexpr(MODE==0){
  if(!valid)return;faiss::gpu::WarpSelect<float,int,true,faiss::gpu::Comparator<float>,32,TQ,128> heap(-CUDART_INF_F,-1,10);
  int lim=len/32*32,i=lane;for(;i<lim;i+=32)heap.add(a.scores[src+i],i);if(i<len)heap.addThreadQ(a.scores[src+i],i);heap.reduce();
  if(lane<10){a.vals[dest+lane]=heap.warpK[0];int ix=heap.warpV[0];a.out[dest+lane]=MapId{a.ids,a.off[l],nb,n}(ix);}
 }else{
  using Q=std::conditional_t<MODE==1,ws::warp_sort_filtered<CAP,false,unsigned,int>,std::conditional_t<MODE==2,ws::warp_sort_distributed<CAP,false,unsigned,int>,ws::warp_sort_immediate<CAP,false,unsigned,int>>>;
  Q queue(10);for(int i=lane;i<((len+W-1)/W)*W;i+=W)queue.add(valid&&i<len?cub::Traits<float>::TwiddleIn(__float_as_uint(a.scores[src+i])):Q::kDummy,valid&&i<len?i:-1);queue.done();
  if(valid)queue.store(reinterpret_cast<unsigned*>(a.vals+dest),a.out+dest,cub::Traits<float>::TwiddleOut,MapId{a.ids,a.off[l],nb,n});
 }
}
__global__ void distributed_block(Args a,int chunk){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}
 int l=lo,n=a.sizes[l],nt=chunk?(n+chunk-1)/chunk:1,local=task-a.tasks[l],qr=local/nt,nb=local%nt*(chunk?chunk:n),len=min(chunk?chunk:n,n-nb);
 LL src=a.sp[l]+(LL)qr*a.ns[l]+nb;int pair=a.pairs[l*a.B+qr];LL dest=(a.pd[pair]+(chunk?nb/chunk:0))*10;
 using Q=ws::block_sort<ws::warp_sort_distributed,16,false,unsigned,int>;Q queue(10);extern __shared__ __align__(256) unsigned char sm[];
 for(int i=threadIdx.x;i<((len+127)/128)*128;i+=128)queue.add(i<len?cub::Traits<float>::TwiddleIn(__float_as_uint(a.scores[src+i])):Q::queue_t::kDummy,i<len?i:-1);
 queue.done(sm);queue.store(reinterpret_cast<unsigned*>(a.vals+dest),a.out+dest,cub::Traits<float>::TwiddleOut,MapId{a.ids,a.off[l],nb,n});
}
extern "C" int direct_select(int mode,int chunk,int nt,Args*a,void*stream){auto st=(cudaStream_t)stream;
 switch(mode){
 case 0:official_select<0,32,2><<<nt,128,0,st>>>(*a,chunk);break;
 case 1:official_select<0,32,4><<<nt,128,0,st>>>(*a,chunk);break;
 case 2:official_select<1,32><<<nt,128,0,st>>>(*a,chunk);break;
 case 3:official_select<2,32><<<nt,128,0,st>>>(*a,chunk);break;
 case 4:official_select<3,32><<<nt,128,0,st>>>(*a,chunk);break;
 case 5:official_select<1,16><<<nt,128,0,st>>>(*a,chunk);break;
 case 6:distributed_block<<<nt,128,ws::calc_smem_size_for_block_wide<unsigned,int>(8,10),st>>>(*a,chunk);break;
 case 7:official_select<3,16><<<nt,128,0,st>>>(*a,chunk);break;
 }return cudaGetLastError();}
