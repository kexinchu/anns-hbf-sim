#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cub/block/block_radix_sort.cuh>
using U64=unsigned long long;
struct Args {const void*x,*q;const unsigned*nx,*nq,*ids;U64*keys,*part;int R,B,M;};
template<bool Half,int BM,int BN,int WM,int WN> struct Config;
template<int BM,int BN,int WM,int WN> struct Config<true,BM,BN,WM,WN>{
 using T=cutlass::half_t;
 using Def=cutlass::gemm::kernel::DefaultGemm<T,cutlass::layout::RowMajor,8,T,cutlass::layout::ColumnMajor,8,float,cutlass::layout::RowMajor,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,cutlass::gemm::GemmShape<BM,BN,64>,cutlass::gemm::GemmShape<WM,WN,64>,cutlass::gemm::GemmShape<16,8,16>,cutlass::epilogue::thread::LinearCombination<float,4,float,float>,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,false,cutlass::arch::OpMultiplyAdd>;
 using Mma=typename Def::Mma;
};
template<int BM,int BN,int WM,int WN> struct Config<false,BM,BN,WM,WN>{
 using T=float;
 using Def=cutlass::gemm::kernel::DefaultGemm<T,cutlass::layout::RowMajor,1,T,cutlass::layout::ColumnMajor,1,float,cutlass::layout::RowMajor,float,cutlass::arch::OpClassSimt,cutlass::arch::Sm80,cutlass::gemm::GemmShape<BM,BN,8>,cutlass::gemm::GemmShape<WM,WN,8>,cutlass::gemm::GemmShape<1,1,1>,cutlass::epilogue::thread::LinearCombination<float,1,float,float>,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,false,cutlass::arch::OpMultiplyAdd>;
 using Mma=typename Def::Mma;
};
template<bool Half,int BM,int BN,int WM,int WN,bool Fuse> __global__ void smalln(Args a){
 using C=Config<Half,BM,BN,WM,WN>;using Mma=typename C::Mma;using T=typename C::T;
 constexpr int Threads=(BM/WM)*(BN/WN)*32,Items=(BN+Threads-1)/Threads;
 using Sort=cub::BlockRadixSort<U64,Threads,Items>;
 union Storage {typename Mma::SharedStorage mma;float scores[BM*BN];typename Sort::TempStorage sort;};
 extern __shared__ __align__(16) unsigned char sm[];auto& shared=*reinterpret_cast<Storage*>(sm);
 int r=blockIdx.y,nb=blockIdx.x*BN,t=threadIdx.x,w=t/32,lane=t%32;
 // Physical query axis is CUTLASS M; candidate axis is N. M=1 is true work.
 typename Mma::IteratorA ia(typename Mma::IteratorA::Params(cutlass::layout::RowMajor(128)),const_cast<T*>(static_cast<const T*>(a.q))+r*16*128,{a.M,128},t,{0,0});
 typename Mma::IteratorB ib(typename Mma::IteratorB::Params(cutlass::layout::ColumnMajor(128)),const_cast<T*>(static_cast<const T*>(a.x))+(U64)r*a.R*128,{128,a.R},t,{0,nb});
 Mma mma(shared.mma,t,w,lane);typename Mma::FragmentC accum;accum.clear();mma(Half?2:16,accum,ia,ib,accum);__syncthreads();
 using IC=typename Mma::Operator::IteratorC;
 if constexpr(Half){IC ic(typename IC::TensorRef(shared.scores,cutlass::layout::RowMajor(BN)),lane);ic.add_tile_offset({w%(BM/WM),w/(BM/WM)});ic.store(accum);}
 else {
  using Policy=typename IC::Policy;auto lc=Policy::get_lane_layout().inverse(lane);int wr=w%(BM/WM),wc=w/(BM/WM);
  for(int im=0;im<IC::Iterations::kRow;im++)for(int m=0;m<Policy::LaneMmaShape::kM;m++){
   int row=wr*WM+lc.row()*Policy::LaneMmaShape::kM+im*IC::Delta::kRow+m;
   for(int in=0;in<IC::Iterations::kColumn;in++)for(int n=0;n<Policy::LaneMmaShape::kN;n++){
    int col=wc*WN+lc.column()*Policy::LaneMmaShape::kN+in*IC::Delta::kColumn+n;
    int ix=(in+IC::Iterations::kColumn*(m+im*Policy::LaneMmaShape::kM))*Policy::LaneMmaShape::kN+n;
    if(row<BM && col<BN)shared.scores[row*BN+col]=accum[ix];
   }
  }
 }
 __syncthreads();
 U64 v[Items];
 #pragma unroll
 for(int j=0;j<Items;j++){
  int c=t*Items+j,i=nb+c;U64 key=~0ULL;
  if(c<BN && i<a.R){float dist=float(a.nx[(U64)r*a.R+i]+a.nq[r])-2.f*shared.scores[c];key=((U64)__float2uint_rn(dist)<<32)|a.ids[(U64)r*a.R+i];}
  v[j]=key;
  if constexpr(!Fuse)if(c<BN && i<a.R)a.keys[(U64)r*a.R+i]=key;
 }
 if constexpr(Fuse){
  __syncthreads();Sort(shared.sort).Sort(v);
  #pragma unroll
  for(int j=0;j<Items;j++)if(t*Items+j<10)a.part[((U64)r*((a.R+BN-1)/BN)+blockIdx.x)*10+t*Items+j]=v[j];
 }
}
template<bool Half,int BM,int BN,int WM,int WN> int launch_impl(int fused,Args a,cudaStream_t st){
 using C=Config<Half,BM,BN,WM,WN>;constexpr int Threads=(BM/WM)*(BN/WN)*32,Items=(BN+Threads-1)/Threads;
 using Sort=cub::BlockRadixSort<U64,Threads,Items>;union Storage {typename C::Mma::SharedStorage mma;float scores[BM*BN];typename Sort::TempStorage sort;};
 if(a.M>BM||a.M<1)return -2;size_t bytes=sizeof(Storage);dim3 grid((a.R+BN-1)/BN,a.B);
 static bool initialized=false;
 if(!initialized){if(bytes>48*1024){auto e=cudaFuncSetAttribute(smalln<Half,BM,BN,WM,WN,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e)return e;e=cudaFuncSetAttribute(smalln<Half,BM,BN,WM,WN,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e)return e;}initialized=true;}
 if(fused)smalln<Half,BM,BN,WM,WN,true><<<grid,Threads,bytes,st>>>(a);
 else smalln<Half,BM,BN,WM,WN,false><<<grid,Threads,bytes,st>>>(a);
 return (int)cudaGetLastError();
}
extern "C" int launch_smalln(int cfg,int fused,Args*a,void*stream){auto st=(cudaStream_t)stream;switch(cfg){
 case 0:return launch_impl<true,16,64,16,32>(fused,*a,st);
 case 1:return launch_impl<true,16,128,16,32>(fused,*a,st);
 case 2:return launch_impl<true,16,256,16,64>(fused,*a,st);
 case 3:return launch_impl<false,4,128,4,128>(fused,*a,st);
 case 4:return launch_impl<false,8,128,8,64>(fused,*a,st);
 case 5:return launch_impl<false,16,128,8,64>(fused,*a,st);
 }return -1;}
