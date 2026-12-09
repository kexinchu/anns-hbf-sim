#include <cuda_runtime.h>
#include <math_constants.h>
#include <raft/matrix/detail/select_warpsort.cuh>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/thread/linear_combination.h>
static int carveout=50;
extern "C" void set_carveout(int value){carveout=value;}
using LL=long long;
struct Args {const float *x,*q;float *scores,*vals;LL *out;const LL *sizes,*off,*ids,*tasks,*pd,*qp,*sp;const int *count,*pairs,*ms,*ns;int B;const float* thresholds;int* kept;int* overflow;int capacity;};
template<int BM,int BN,int WM,int WN> struct Config {
 using Def=cutlass::gemm::kernel::DefaultGemm<float,cutlass::layout::RowMajor,1,float,cutlass::layout::ColumnMajor,1,float,cutlass::layout::RowMajor,float,cutlass::arch::OpClassSimt,cutlass::arch::Sm80,cutlass::gemm::GemmShape<BM,BN,8>,cutlass::gemm::GemmShape<WM,WN,8>,cutlass::gemm::GemmShape<1,1,1>,cutlass::epilogue::thread::LinearCombination<float,1,float,float>,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,false,cutlass::arch::OpMultiplyAdd>;
 using Mma=typename Def::Mma;static constexpr int Threads=(BM/WM)*(BN/WN)*32;
 union Storage {typename Mma::SharedStorage main;float score[16*BN];};
};
template<int BN> __device__ void select_row(const float* s,int row,int stride,int l,int qr,int nb,Args a){
 int lane=threadIdx.x%32,q=a.pairs[l*a.B+qr]/256;float tau=a.thresholds[q];
 for(int j=lane;j<BN;j+=32){
  bool valid=nb+j<a.sizes[l];float v=valid?s[(LL)row*stride+j]:-CUDART_INF_F;
  bool pass=valid&&v>=tau;unsigned mask=__ballot_sync(0xffffffff,pass);int total=__popc(mask);
  if(total){int begin=0;if(lane==0)begin=atomicAdd(a.kept+q,total);begin=__shfl_sync(0xffffffff,begin,0);
   if(pass){int slot=begin+__popc(mask&((1u<<lane)-1));if(slot<a.capacity){a.vals[(LL)q*a.capacity+slot]=v;a.out[(LL)q*a.capacity+slot]=a.ids[a.off[l]+nb+j];}else atomicExch(a.overflow,1);}
  }
 }
}
template<int BM,int BN,int WM,int WN,bool Fuse> __global__ __launch_bounds__((Config<BM,BN,WM,WN>::Threads),((Config<BM,BN,WM,WN>::Threads==256)?2:4)) void cutlass_filter(Args a){
 using C=Config<BM,BN,WM,WN>;using Mma=typename C::Mma;
 extern __shared__ __align__(16) unsigned char sm[];auto &shared=*reinterpret_cast<typename C::Storage*>(sm);
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}int l=lo,nt=(a.ns[l]+BN-1)/BN,local=task-a.tasks[l],mb=(local/nt)*BM,nb=(local%nt)*BN;
 int tid=threadIdx.x,w=tid/32,lane=tid%32;
 typename Mma::IteratorA ia(typename Mma::IteratorA::Params(cutlass::layout::RowMajor(200)),const_cast<float*>(a.q)+a.qp[l]*200,{a.ms[l],200},tid,{mb,0});
 typename Mma::IteratorB ib(typename Mma::IteratorB::Params(cutlass::layout::ColumnMajor(200)),const_cast<float*>(a.x)+a.off[l]*200,{200,a.ns[l]},tid,{0,nb});
 Mma mma(shared.main,tid,w,lane);typename Mma::FragmentC accum;accum.clear();mma(25,accum,ia,ib,accum);__syncthreads();
 using IC=typename Mma::Operator::IteratorC;
 using Policy=typename IC::Policy;
 auto lane_layout=Policy::get_lane_layout();auto lc=lane_layout.inverse(lane);
 int wr=w%(BM/WM),wc=w/(BM/WM);
 for(int stripe=0;stripe<BM;stripe+=16){
  // CUTLASS SIMT IteratorC's exact register-to-matrix mapping, streamed in16-row stripes.
  #pragma unroll
  for(int im=0;im<IC::Iterations::kRow;im++){
   #pragma unroll
   for(int m=0;m<Policy::LaneMmaShape::kM;m++){
    int r=wr*WM+lc.row()*Policy::LaneMmaShape::kM+im*IC::Delta::kRow+m;
    if(r>=stripe&&r<stripe+16){
     #pragma unroll
     for(int in=0;in<IC::Iterations::kColumn;in++){
      #pragma unroll
      for(int n=0;n<Policy::LaneMmaShape::kN;n++){
       int c=wc*WN+lc.column()*Policy::LaneMmaShape::kN+in*IC::Delta::kColumn+n;
       int ix=(in+IC::Iterations::kColumn*(m+im*Policy::LaneMmaShape::kM))*Policy::LaneMmaShape::kN+n;
       shared.score[(r-stripe)*BN+c]=accum[ix];
      }
     }
    }
   }
  }
  __syncthreads();
  if constexpr(Fuse){
   for(int r=w;r<16;r+=C::Threads/32)if(mb+stripe+r<a.count[l]&&nb<a.sizes[l])select_row<BN>(shared.score,r,BN,l,mb+stripe+r,nb,a);
  }else{
   for(int i=tid;i<16*BN;i+=C::Threads){int r=stripe+i/BN,c=i%BN;if(mb+r<a.ms[l]&&nb+c<a.ns[l])a.scores[a.sp[l]+(LL)(mb+r)*a.ns[l]+nb+c]=shared.score[i];}
  }
  __syncthreads();
 }
}
template<int BN> __global__ void select_global(Args a){int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}int l=lo,nt=(a.sizes[l]+BN-1)/BN,local=task-a.tasks[l],qr=(local/nt)*4+threadIdx.x/32,nb=(local%nt)*BN;if(qr<a.count[l])select_row<BN>(a.scores+a.sp[l]+nb,qr,a.ns[l],l,qr,nb,a);}
extern "C" __global__ void pack_queries(const float* q,float* qg,const int* count,const int* pairs,const int* ms,const LL* qp,int B){int l=blockIdx.x;for(int i=threadIdx.x;i<ms[l]*200;i+=256){int r=i/200;qg[qp[l]*200+i]=r<count[l]?q[(LL)(pairs[l*B+r]/256)*200+i%200]:0;}}
template<int BM,int BN,int WM,int WN> int launch_impl(int mode,int nt,Args a,cudaStream_t st){using C=Config<BM,BN,WM,WN>;int bytes=sizeof(typename C::Storage);cudaFuncSetAttribute(cutlass_filter<BM,BN,WM,WN,true>,cudaFuncAttributePreferredSharedMemoryCarveout,carveout);cudaFuncSetAttribute(cutlass_filter<BM,BN,WM,WN,false>,cudaFuncAttributePreferredSharedMemoryCarveout,carveout);if(mode==1){cudaFuncSetAttribute(cutlass_filter<BM,BN,WM,WN,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cutlass_filter<BM,BN,WM,WN,true><<<nt,C::Threads,bytes,st>>>(a);}else{cudaFuncSetAttribute(cutlass_filter<BM,BN,WM,WN,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cutlass_filter<BM,BN,WM,WN,false><<<nt,C::Threads,bytes,st>>>(a);}return cudaGetLastError();}
extern "C" int launch(int cfg,int mode,int nt,Args* a,void* stream){if(cfg!=1)return -1;return launch_impl<64,128,32,64>(mode,nt,*a,(cudaStream_t)stream);}
extern "C" int select_launch(int bn,int nt,Args* a,void* stream){if(bn==128)select_global<128><<<nt,128,0,(cudaStream_t)stream>>>(*a);else if(bn==256)select_global<256><<<nt,128,0,(cudaStream_t)stream>>>(*a);else if(bn==512)select_global<512><<<nt,128,0,(cudaStream_t)stream>>>(*a);else select_global<1024><<<nt,128,0,(cudaStream_t)stream>>>(*a);return cudaGetLastError();}
extern "C" int pack_launch(const float*q,float*qg,const int*c,const int*p,const int*m,const LL*qp,int B,void*st){pack_queries<<<4096,256,0,(cudaStream_t)st>>>(q,qg,c,p,m,qp,B);return cudaGetLastError();}

namespace ws=raft::matrix::detail::select::warpsort;
struct OutputId {const LL* ids;LL base;__device__ LL operator()(int i)const{return i>=0?ids[base+i]:-1;}};
__global__ void final_select(const float* vals,const LL* ids,const int* counts,int capacity,float* outv,LL* outi){
 int q=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32,n=min(counts[q],capacity);
 using Q=ws::warp_sort_distributed<32,false,unsigned,int>;Q queue(10);
 for(int j=lane;j<((n+31)/32)*32;j+=32)queue.add(j<n?cub::Traits<float>::TwiddleIn(__float_as_uint(vals[(LL)q*capacity+j])):Q::kDummy,j<n?j:-1);
 queue.done();queue.store(reinterpret_cast<unsigned*>(outv+q*10),outi+q*10,cub::Traits<float>::TwiddleOut,OutputId{ids,(LL)q*capacity});
}
extern "C" int finish(const float*v,const LL*i,const int*c,int capacity,float*ov,LL*oi,void*st){final_select<<<512,128,0,(cudaStream_t)st>>>(v,i,c,capacity,ov,oi);return cudaGetLastError();}
__global__ void count_scores(Args a){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.qp[mid]<=task)lo=mid;else hi=mid;}int l=lo,r=task-a.qp[l],q=a.pairs[l*a.B+r]/256;int n=0;
 for(int j=threadIdx.x;j<a.sizes[l];j+=blockDim.x)n+=a.scores[a.sp[l]+(LL)r*a.ns[l]+j]>=a.thresholds[q];
 for(int z=16;z;z/=2)n+=__shfl_down_sync(0xffffffff,n,z);
 if(threadIdx.x%32==0)atomicAdd(a.kept+q,n);
}
extern "C" int count_all(int rows,Args*a,void*st){count_scores<<<rows,128,0,(cudaStream_t)st>>>(*a);return cudaGetLastError();}
__global__ void filter_scores(Args a){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.qp[mid]<=task)lo=mid;else hi=mid;}
 int l=lo,r=task-a.qp[l],q=a.pairs[l*a.B+r]/256,lane=threadIdx.x%32;float tau=a.thresholds[q];
 for(int j=threadIdx.x;j<((a.sizes[l]+127)/128)*128;j+=128){
  bool valid=j<a.sizes[l];float v=valid?a.scores[a.sp[l]+(LL)r*a.ns[l]+j]:-CUDART_INF_F;bool pass=valid&&v>=tau;unsigned mask=__ballot_sync(0xffffffff,pass);int total=__popc(mask);
  if(total){int begin=0;if(lane==0)begin=atomicAdd(a.kept+q,total);begin=__shfl_sync(0xffffffff,begin,0);if(pass){int slot=begin+__popc(mask&((1u<<lane)-1));if(slot<a.capacity){a.vals[(LL)q*a.capacity+slot]=v;a.out[(LL)q*a.capacity+slot]=a.ids[a.off[l]+j];}else atomicExch(a.overflow,1);}}
 }
}
extern "C" int post_filter(int rows,Args*a,void*st){filter_scores<<<rows,128,0,(cudaStream_t)st>>>(*a);return cudaGetLastError();}
