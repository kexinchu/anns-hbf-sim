#include <cuda_runtime.h>
#include <math_constants.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#ifndef KB
#define KB 8
#endif
#ifndef TRANSPOSE_X
#define TRANSPOSE_X 0
#endif
#ifndef TRANSPOSE_Q
#define TRANSPOSE_Q 0
#endif
using LA=typename std::conditional<TRANSPOSE_Q,cutlass::layout::ColumnMajor,cutlass::layout::RowMajor>::type;
using LB=typename std::conditional<TRANSPOSE_X,cutlass::layout::RowMajor,cutlass::layout::ColumnMajor>::type;
static int carveout=50;
extern "C" void set_carveout(int value){carveout=value;}
using LL=long long;
struct Args {const float *x,*q;float *scores,*vals;LL *out;const LL *sizes,*off,*ids,*tasks,*pd,*qp,*sp;const int *count,*pairs,*ms,*ns;int B;};
template<int BM,int BN,int WM,int WN> struct Config {
 using Def=cutlass::gemm::kernel::DefaultGemm<float,LA,1,float,LB,1,float,cutlass::layout::RowMajor,float,cutlass::arch::OpClassSimt,cutlass::arch::Sm80,cutlass::gemm::GemmShape<BM,BN,KB>,cutlass::gemm::GemmShape<WM,WN,KB>,cutlass::gemm::GemmShape<1,1,1>,cutlass::epilogue::thread::LinearCombination<float,1,float,float>,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,false,cutlass::arch::OpMultiplyAdd>;
 using Mma=typename Def::Mma;static constexpr int Threads=(BM/WM)*(BN/WN)*32;
 union Storage {typename Mma::SharedStorage main;float score[16*BN];};
};
template<int BN> __device__ void select_row(const float* s,int row,int stride,int l,int qr,int nb,Args a){
 int lane=threadIdx.x%32;float v[BN/32];int ix[BN/32];
 #pragma unroll
 for(int j=0;j<BN/32;j++){ix[j]=lane+j*32;v[j]=nb+ix[j]<a.sizes[l]?s[(LL)row*stride+ix[j]]:-CUDART_INF_F;}
 int pair=a.pairs[l*a.B+qr];LL dest=(a.pd[pair]+nb/BN)*10;
 for(int k=0;k<10;k++){float best=-CUDART_INF_F;int bi=2147483647;
 #pragma unroll
 for(int j=0;j<BN/32;j++)if(v[j]>best||(v[j]==best&&ix[j]<bi)){best=v[j];bi=ix[j];}
 for(int z=16;z;z/=2){float b=__shfl_down_sync(0xffffffff,best,z);int i=__shfl_down_sync(0xffffffff,bi,z);if(b>best||(b==best&&i<bi)){best=b;bi=i;}}
 best=__shfl_sync(0xffffffff,best,0);bi=__shfl_sync(0xffffffff,bi,0);
 if(lane==0){a.vals[dest+k]=best;a.out[dest+k]=nb+bi<a.sizes[l]?a.ids[a.off[l]+nb+bi]:-1;}
 #pragma unroll
 for(int j=0;j<BN/32;j++)if(ix[j]==bi)v[j]=-CUDART_INF_F;
 }
}
template<int BM,int BN,int WM,int WN,bool Fuse> __global__ __launch_bounds__((Config<BM,BN,WM,WN>::Threads),((Config<BM,BN,WM,WN>::Threads==256)?2:4)) void cutlass_grouped(Args a){
 using C=Config<BM,BN,WM,WN>;using Mma=typename C::Mma;
 extern __shared__ __align__(16) unsigned char sm[];auto &shared=*reinterpret_cast<typename C::Storage*>(sm);
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}int l=lo,nt=(a.ns[l]+BN-1)/BN,local=task-a.tasks[l],mb=(local/nt)*BM,nb=(local%nt)*BN;
 int tid=threadIdx.x,w=tid/32,lane=tid%32;
 typename Mma::IteratorA ia(typename Mma::IteratorA::Params(LA(TRANSPOSE_Q?a.ms[l]:200)),const_cast<float*>(a.q)+a.qp[l]*200,{a.ms[l],200},tid,{mb,0});
 typename Mma::IteratorB ib(typename Mma::IteratorB::Params(LB(TRANSPOSE_X?a.ns[l]:200)),const_cast<float*>(a.x)+a.off[l]*200,{200,a.ns[l]},tid,{0,nb});
 Mma mma(shared.main,tid,w,lane);typename Mma::FragmentC accum;accum.clear();mma((200+KB-1)/KB,accum,ia,ib,accum);__syncthreads();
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
extern "C" __global__ void pack_queries(const float* q,float* qg,const int* count,const int* pairs,const int* ms,const LL* qp,int B){
 int l=blockIdx.x;__shared__ float tile[32][33];
 for(int r0=0;r0<ms[l];r0+=32)for(int d0=0;d0<200;d0+=32){
  for(int i=threadIdx.x;i<1024;i+=256){int r=r0+i/32,d=d0+i%32;tile[i/32][i%32]=(r<count[l]&&d<200)?q[(LL)(pairs[l*B+r]/256)*200+d]:0;}
  __syncthreads();
  for(int i=threadIdx.x;i<1024;i+=256){int r=r0+i%32,d=d0+i/32;if(r<ms[l]&&d<200)qg[qp[l]*200+(LL)d*ms[l]+r]=tile[i%32][i/32];}
  __syncthreads();
 }
}
template<int BM,int BN,int WM,int WN> int launch_impl(int mode,int nt,Args a,cudaStream_t st){using C=Config<BM,BN,WM,WN>;int bytes=sizeof(typename C::Storage);cudaFuncSetAttribute(cutlass_grouped<BM,BN,WM,WN,true>,cudaFuncAttributePreferredSharedMemoryCarveout,carveout);cudaFuncSetAttribute(cutlass_grouped<BM,BN,WM,WN,false>,cudaFuncAttributePreferredSharedMemoryCarveout,carveout);if(mode==1){cudaFuncSetAttribute(cutlass_grouped<BM,BN,WM,WN,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cutlass_grouped<BM,BN,WM,WN,true><<<nt,C::Threads,bytes,st>>>(a);}else{cudaFuncSetAttribute(cutlass_grouped<BM,BN,WM,WN,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cutlass_grouped<BM,BN,WM,WN,false><<<nt,C::Threads,bytes,st>>>(a);}return cudaGetLastError();}
extern "C" int launch(int cfg,int mode,int nt,Args* a,void* stream){auto st=(cudaStream_t)stream;switch(cfg){case 0:return launch_impl<32,128,16,64>(mode,nt,*a,st);case 1:return launch_impl<64,128,32,64>(mode,nt,*a,st);case 2:return launch_impl<128,128,32,64>(mode,nt,*a,st);case 3:return launch_impl<64,256,32,64>(mode,nt,*a,st);case 4:return launch_impl<32,128,16,32>(mode,nt,*a,st);case 5:return launch_impl<64,128,16,64>(mode,nt,*a,st);}return -1;}
extern "C" int select_launch(int bn,int nt,Args* a,void* stream){if(bn==128)select_global<128><<<nt,128,0,(cudaStream_t)stream>>>(*a);else if(bn==256)select_global<256><<<nt,128,0,(cudaStream_t)stream>>>(*a);else if(bn==512)select_global<512><<<nt,128,0,(cudaStream_t)stream>>>(*a);else select_global<1024><<<nt,128,0,(cudaStream_t)stream>>>(*a);return cudaGetLastError();}
extern "C" int pack_launch(const float*q,float*qg,const int*c,const int*p,const int*m,const LL*qp,int B,void*st){pack_queries<<<4096,256,0,(cudaStream_t)st>>>(q,qg,c,p,m,qp,B);return cudaGetLastError();}
