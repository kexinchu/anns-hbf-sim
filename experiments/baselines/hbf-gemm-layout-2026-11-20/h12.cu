#include <cuda_runtime.h>
#include <math_constants.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/thread/linear_combination.h>
static int carveout=50;
extern "C" void set_carveout(int value){carveout=value;}
using LL=long long;
struct Args {const float *x,*q;float *scores,*vals;LL *out;const LL *sizes,*off,*ids,*tasks,*pd,*qp,*sp;const int *count,*pairs,*ms,*ns;int B;};
template<int BM,int BN,int WM,int WN> struct Config {
 using Def=cutlass::gemm::kernel::DefaultGemm<float,cutlass::layout::RowMajor,1,float,cutlass::layout::ColumnMajor,1,float,cutlass::layout::RowMajor,float,cutlass::arch::OpClassSimt,cutlass::arch::Sm80,cutlass::gemm::GemmShape<BM,BN,8>,cutlass::gemm::GemmShape<WM,WN,8>,cutlass::gemm::GemmShape<1,1,1>,cutlass::epilogue::thread::LinearCombination<float,1,float,float>,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,false,cutlass::arch::OpMultiplyAdd>;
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

struct AsyncStorage {float A[2][64*12];float B[2][128*12];};
union Shared {AsyncStorage main;float score[16*128];};


struct CopyState {const float *qa,*xb;unsigned sa,sb;int za,zb,zc;};
template<int Mode> __device__ __forceinline__ void copy_state(CopyState const& c,int stage){
 unsigned a=c.sa+stage*64*12*4,b=c.sb+stage*128*12*4;
 if constexpr(Mode==0){
  *reinterpret_cast<float4*>(__cvta_shared_to_generic(a))=c.za?*reinterpret_cast<const float4*>(c.qa):make_float4(0,0,0,0);
  *reinterpret_cast<float4*>(__cvta_shared_to_generic(b))=c.zb?*reinterpret_cast<const float4*>(c.xb):make_float4(0,0,0,0);
  *reinterpret_cast<float4*>(__cvta_shared_to_generic(b+64*12*4))=c.zc?*reinterpret_cast<const float4*>(c.xb+12800):make_float4(0,0,0,0);
 } else {
  asm volatile("{ .reg .u64 g; .reg .u32 d; cp.async.ca.shared.global [%0], [%2], 16, %4; cp.async.ca.shared.global [%1], [%3], 16, %5; add.u64 g,%3,51200; add.u32 d,%1,3072; cp.async.ca.shared.global [d], [g], 16, %6; cp.async.commit_group; }"::"r"(a),"r"(b),"l"(c.qa),"l"(c.xb),"r"(c.za),"r"(c.zb),"r"(c.zc):"memory");
 }
}
template<int Mode,int RegPrefetch> __global__ __launch_bounds__(128,4) void mainloop(Args a){
 constexpr int BM=64,BN=128,WM=32,WN=64;constexpr bool Fuse=false;
 using C=Config<BM,BN,WM,WN>;using Mma=typename C::Mma;using Warp=cutlass::gemm::warp::MmaSimt<cutlass::gemm::GemmShape<32,64,8>,float,cutlass::layout::RowMajor,float,cutlass::layout::ColumnMajor,float,cutlass::layout::RowMajor,typename Mma::Operator::Policy>;
 extern __shared__ __align__(16) unsigned char sm[];auto& shared=*reinterpret_cast<Shared*>(sm);
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}
 int l=lo,nt=(a.ns[l]+BN-1)/BN,local=task-a.tasks[l],mb=local/nt*BM,nb=local%nt*BN;
 int tid=threadIdx.x,w=tid/32,lane=tid%32;
 const float* q=a.q+a.qp[l]*200+(LL)mb*200;const float* x=a.x+a.off[l]*200+(LL)nb*200;
 int mv=a.ms[l]-mb,nv=a.ns[l]-nb;
 int row=tid/2,kk=(tid%2)*4;
 CopyState cs{q+(LL)row*200+kk,x+(LL)row*200+kk,(unsigned)__cvta_generic_to_shared(shared.main.A[0]+row*12+kk),(unsigned)__cvta_generic_to_shared(shared.main.B[0]+row*12+kk),row<mv?16:0,row<nv?16:0,row+64<nv?16:0};
 typename Mma::FragmentC accum;accum.clear();Warp warp_mma;
 if constexpr(Mode==2){copy_state<Mode>(cs,0);cs.qa+=8;cs.xb+=8;asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();}
 #pragma unroll 1
 for(int tile=0;tile<25;tile++){
  int stage=tile&1;
  if constexpr(Mode==2){if(tile<24){copy_state<Mode>(cs,stage^1);cs.qa+=8;cs.xb+=8;}}
  else {copy_state<Mode>(cs,stage);cs.qa+=8;cs.xb+=8;if constexpr(Mode==1)asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();}
  typename Warp::IteratorA wa({shared.main.A[stage],cutlass::layout::RowMajor(12)},lane);
  typename Warp::IteratorB wb({shared.main.B[stage],cutlass::layout::ColumnMajor(12)},lane);
  wa.add_tile_offset({w%2,0});wb.add_tile_offset({0,w/2});
  typename Warp::FragmentA af[2];typename Warp::FragmentB bf[2];
  if constexpr(RegPrefetch){wa.load(af[0]);wb.load(bf[0]);++wa;++wb;}
  #pragma unroll
  for(int k=0;k<8;k++){
   if constexpr(RegPrefetch){if(k<7){wa.load(af[(k+1)%2]);wb.load(bf[(k+1)%2]);++wa;++wb;}warp_mma(accum,af[k%2],bf[k%2],accum);}
   else {wa.load(af[0]);wb.load(bf[0]);++wa;++wb;warp_mma(accum,af[0],bf[0],accum);}
  }
  if constexpr(Mode==2)asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
 }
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
extern "C" __global__ void pack_queries(const float* q,float* qg,const int* count,const int* pairs,const int* ms,const LL* qp,int B){int l=blockIdx.x;for(int i=threadIdx.x;i<ms[l]*200;i+=256){int r=i/200;qg[qp[l]*200+i]=r<count[l]?q[(LL)(pairs[l*B+r]/256)*200+i%200]:0;}}

template<int Mode,int P> int launch_one(int nt,Args a,cudaStream_t st){
 cudaFuncSetAttribute(mainloop<Mode,P>,cudaFuncAttributePreferredSharedMemoryCarveout,50);
 mainloop<Mode,P><<<nt,128,sizeof(Shared),st>>>(a);return cudaGetLastError();
}
extern "C" int launch(int cfg,int mode,int nt,Args*a,void*st){switch(cfg){case 0:return launch_one<0,0>(nt,*a,(cudaStream_t)st);case 1:return launch_one<0,1>(nt,*a,(cudaStream_t)st);case 2:return launch_one<1,0>(nt,*a,(cudaStream_t)st);case 3:return launch_one<1,1>(nt,*a,(cudaStream_t)st);case 4:return launch_one<2,0>(nt,*a,(cudaStream_t)st);case 5:return launch_one<2,1>(nt,*a,(cudaStream_t)st);}return -1;}
extern "C" int select_launch(int,int,Args*,void*){return -1;}
extern "C" int pack_launch(const float*q,float*qg,const int*c,const int*p,const int*m,const LL*qp,int B,void*st){pack_queries<<<4096,256,0,(cudaStream_t)st>>>(q,qg,c,p,m,qp,B);return cudaGetLastError();}
