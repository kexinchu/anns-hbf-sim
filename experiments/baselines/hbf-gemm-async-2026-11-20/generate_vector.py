from pathlib import Path
s=Path('async.cu').read_text()
Path('relaxed.cu').write_text(s.replace('__launch_bounds__(128,4)','__launch_bounds__(128,3)'))
s=s.replace('float A[2][8*68];float B[2][8*132];','float A[2][64*12];float B[2][128*12];')
start=s.index('template<int Mode> __device__');end=s.index('template<int Mode,int RegPrefetch> __global__',start)
copy=r'''
template<int Mode> __device__ __forceinline__ void copy_tile(Shared &shared,int stage,int tile,const float* q,const float* x,int mvalid,int nvalid){
 int tid=threadIdx.x,k=(tid%2)*4,row=tid/2;
 {const float* src=q+(LL)row*200+tile*8+k;float* dst=shared.main.A[stage]+row*12+k;
  if constexpr(Mode==0)*reinterpret_cast<float4*>(dst)=row<mvalid?*reinterpret_cast<const float4*>(src):make_float4(0,0,0,0);
  else{unsigned addr=__cvta_generic_to_shared(dst);int bytes=row<mvalid?16:0;asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(addr),"l"(src),"r"(bytes):"memory");}}
 #pragma unroll
 for(int j=0;j<2;j++){
  int r=row+j*64;const float* src=x+(LL)r*200+tile*8+k;float* dst=shared.main.B[stage]+r*12+k;
  if constexpr(Mode==0)*reinterpret_cast<float4*>(dst)=r<nvalid?*reinterpret_cast<const float4*>(src):make_float4(0,0,0,0);
  else{unsigned addr=__cvta_generic_to_shared(dst);int bytes=r<nvalid?16:0;asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(addr),"l"(src),"r"(bytes):"memory");}
 }
 if constexpr(Mode>0)asm volatile("cp.async.commit_group;":::"memory");
}
'''
s=s[:start]+copy+s[end:]
s=s.replace('__launch_bounds__(128,4)','__launch_bounds__(128,3)')
s=s.replace('using Warp=typename Mma::Operator;', '''using Warp=cutlass::gemm::warp::MmaSimt<cutlass::gemm::GemmShape<32,64,8>,float,cutlass::layout::RowMajor,float,cutlass::layout::ColumnMajor,float,cutlass::layout::RowMajor,typename Mma::Operator::Policy>;''')
s=s.replace('cutlass::layout::ColumnMajor(68)','cutlass::layout::RowMajor(12)').replace('cutlass::layout::RowMajor(132)','cutlass::layout::ColumnMajor(12)')
# Epilogue uses the same accumulator policy as the baseline; only operand iterator layouts differ.
Path('vector.cu').write_text(s)
