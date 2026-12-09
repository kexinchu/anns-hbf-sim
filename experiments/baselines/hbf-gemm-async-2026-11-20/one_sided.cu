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

struct AsyncStorage {float A[2][8*68];float B[2][8*132];};
union Shared {AsyncStorage main;float score[16*128];};
template<int Mode> __device__ __forceinline__ void copy_naive(Shared &shared,int stage,int tile,const float* q,const float* x,int mvalid,int nvalid){
 int tid=threadIdx.x,k=tid%8,row=tid/8;
 #pragma unroll
 for(int j=0;j<4;j++){
  int r=row+j*16;const float* src=q+(LL)r*200+tile*8+k;float* dst=shared.main.A[stage]+k*68+r;
  if constexpr(Mode==0)*dst=r<mvalid?*src:0.f;
  else {unsigned addr=__cvta_generic_to_shared(dst);int bytes=r<mvalid?4:0;asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(addr),"l"(src),"r"(bytes):"memory");}
 }
 #pragma unroll
 for(int j=0;j<8;j++){
  int r=row+j*16;const float* src=x+(LL)r*200+tile*8+k;float* dst=shared.main.B[stage]+k*132+r;
  if constexpr(Mode==0)*dst=r<nvalid?*src:0.f;
  else {unsigned addr=__cvta_generic_to_shared(dst);int bytes=r<nvalid?4:0;asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(addr),"l"(src),"r"(bytes):"memory");}
 }
 if constexpr(Mode>0)asm volatile("cp.async.commit_group;":::"memory");
}
template<int Mode> __device__ __forceinline__ void copy_tile(Shared& shared,int stage,int tile,const float*q,const float*x,int mv,int nv){
 if constexpr(Mode==0)copy_naive<0>(shared,stage,tile,q,x,mv,nv);
 else {int row=threadIdx.x/8,k=threadIdx.x%8;const float*qa=q+(LL)row*200+tile*8+k;const float*xb=x+(LL)row*200+tile*8+k;unsigned sa=__cvta_generic_to_shared(shared.main.A[stage]+k*68+row),sb=__cvta_generic_to_shared(shared.main.B[stage]+k*132+row);
 asm volatile("{ .reg .u64 g; .reg .u32 d, r, sz; .reg .pred p;\nadd.u64 g, %0, 0;\nadd.u32 d, %2, 0;\nadd.s32 r, %4, 0;\nsetp.lt.s32 p, r, %5;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %0, 12800;\nadd.u32 d, %2, 64;\nadd.s32 r, %4, 16;\nsetp.lt.s32 p, r, %5;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %0, 25600;\nadd.u32 d, %2, 128;\nadd.s32 r, %4, 32;\nsetp.lt.s32 p, r, %5;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %0, 38400;\nadd.u32 d, %2, 192;\nadd.s32 r, %4, 48;\nsetp.lt.s32 p, r, %5;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %1, 0;\nadd.u32 d, %3, 0;\nadd.s32 r, %4, 0;\nsetp.lt.s32 p, r, %6;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %1, 12800;\nadd.u32 d, %3, 64;\nadd.s32 r, %4, 16;\nsetp.lt.s32 p, r, %6;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %1, 25600;\nadd.u32 d, %3, 128;\nadd.s32 r, %4, 32;\nsetp.lt.s32 p, r, %6;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %1, 38400;\nadd.u32 d, %3, 192;\nadd.s32 r, %4, 48;\nsetp.lt.s32 p, r, %6;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %1, 51200;\nadd.u32 d, %3, 256;\nadd.s32 r, %4, 64;\nsetp.lt.s32 p, r, %6;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %1, 64000;\nadd.u32 d, %3, 320;\nadd.s32 r, %4, 80;\nsetp.lt.s32 p, r, %6;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %1, 76800;\nadd.u32 d, %3, 384;\nadd.s32 r, %4, 96;\nsetp.lt.s32 p, r, %6;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\nadd.u64 g, %1, 89600;\nadd.u32 d, %3, 448;\nadd.s32 r, %4, 112;\nsetp.lt.s32 p, r, %6;\nselp.u32 sz, 4, 0, p;\ncp.async.ca.shared.global [d], [g], 4, sz;\ncp.async.commit_group;\n}"::"l"(qa),"l"(xb),"r"(sa),"r"(sb),"r"(row),"r"(mv),"r"(nv):"memory");}
}
template<int Mode,int RegPrefetch> __global__ __launch_bounds__(128,4) void mainloop(Args a){
 constexpr int BM=64,BN=128,WM=32,WN=64;constexpr bool Fuse=false;
 using C=Config<BM,BN,WM,WN>;using Mma=typename C::Mma;using Warp=typename Mma::Operator;
 extern __shared__ __align__(16) unsigned char sm[];auto& shared=*reinterpret_cast<Shared*>(sm);
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}
 int l=lo,nt=(a.ns[l]+BN-1)/BN,local=task-a.tasks[l],mb=local/nt*BM,nb=local%nt*BN;
 int tid=threadIdx.x,w=tid/32,lane=tid%32;
 const float* q=a.q+a.qp[l]*200+(LL)mb*200;const float* x=a.x+a.off[l]*200+(LL)nb*200;
 int mv=a.ms[l]-mb,nv=a.ns[l]-nb;
 typename Mma::FragmentC accum;accum.clear();Warp warp_mma;
 if constexpr(Mode==2){copy_tile<Mode>(shared,0,0,q,x,mv,nv);asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();}
 #pragma unroll 1
 for(int tile=0;tile<25;tile++){
  int stage=tile&1;
  if constexpr(Mode==2){if(tile<24)copy_tile<Mode>(shared,stage^1,tile+1,q,x,mv,nv);}
  else {copy_tile<Mode>(shared,stage,tile,q,x,mv,nv);if constexpr(Mode==1)asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();}
  typename Warp::IteratorA wa({shared.main.A[stage],cutlass::layout::ColumnMajor(68)},lane);
  typename Warp::IteratorB wb({shared.main.B[stage],cutlass::layout::RowMajor(132)},lane);
  wa.add_tile_offset({w%2,0});wb.add_tile_offset({0,w/2});
  typename Warp::FragmentA af[2];typename Warp::FragmentB bf[2];
  if constexpr(RegPrefetch==1||RegPrefetch==2){wa.load(af[0]);++wa;}
  if constexpr(RegPrefetch==1||RegPrefetch==3){wb.load(bf[0]);++wb;}
  #pragma unroll
  for(int k=0;k<8;k++){
   if constexpr(RegPrefetch==1){if(k<7){wa.load(af[(k+1)%2]);wb.load(bf[(k+1)%2]);++wa;++wb;}warp_mma(accum,af[k%2],bf[k%2],accum);}
   else if constexpr(RegPrefetch==2){if(k<7){wa.load(af[(k+1)%2]);++wa;}wb.load(bf[0]);++wb;warp_mma(accum,af[k%2],bf[0],accum);}
   else if constexpr(RegPrefetch==3){if(k<7){wb.load(bf[(k+1)%2]);++wb;}wa.load(af[0]);++wa;warp_mma(accum,af[0],bf[k%2],accum);}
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
extern "C" int launch(int cfg,int mode,int nt,Args*a,void*st){switch(cfg){case 0:return launch_one<0,0>(nt,*a,(cudaStream_t)st);case 1:return launch_one<0,1>(nt,*a,(cudaStream_t)st);case 2:return launch_one<1,0>(nt,*a,(cudaStream_t)st);case 3:return launch_one<1,1>(nt,*a,(cudaStream_t)st);case 4:return launch_one<2,0>(nt,*a,(cudaStream_t)st);case 5:return launch_one<2,1>(nt,*a,(cudaStream_t)st);case 6:return launch_one<2,2>(nt,*a,(cudaStream_t)st);case 7:return launch_one<2,3>(nt,*a,(cudaStream_t)st);}return -1;}
extern "C" int select_launch(int,int,Args*,void*){return -1;}
extern "C" int pack_launch(const float*q,float*qg,const int*c,const int*p,const int*m,const LL*qp,int B,void*st){pack_queries<<<4096,256,0,(cudaStream_t)st>>>(q,qg,c,p,m,qp,B);return cudaGetLastError();}
