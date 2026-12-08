from pathlib import Path
s=Path('async.cu').read_text().replace('void copy_tile(','void copy_naive(')
body=['{ .reg .u64 g; .reg .u32 d, r, sz; .reg .pred p;']
for which,n in [('A',4),('B',8)]:
 src,sm,valid=('%0','%2','%5') if which=='A' else ('%1','%3','%6')
 for j in range(n):
  body.extend([f'add.u64 g, {src}, {j*12800};',f'add.u32 d, {sm}, {j*64};',f'add.s32 r, %4, {j*16};',f'setp.lt.s32 p, r, {valid};','selp.u32 sz, 4, 0, p;','cp.async.ca.shared.global [d], [g], 4, sz;'])
body.extend(['cp.async.commit_group;','}'])
text='\n'.join(body).replace('\n','\\n')
copy='''template<int Mode> __device__ __forceinline__ void copy_tile(Shared& shared,int stage,int tile,const float*q,const float*x,int mv,int nv){
 if constexpr(Mode==0)copy_naive<0>(shared,stage,tile,q,x,mv,nv);
 else {int row=threadIdx.x/8,k=threadIdx.x%8;const float*qa=q+(LL)row*200+tile*8+k;const float*xb=x+(LL)row*200+tile*8+k;unsigned sa=__cvta_generic_to_shared(shared.main.A[stage]+k*68+row),sb=__cvta_generic_to_shared(shared.main.B[stage]+k*132+row);
 asm volatile("'''+text+'''"::"l"(qa),"l"(xb),"r"(sa),"r"(sb),"r"(row),"r"(mv),"r"(nv):"memory");}
}
'''
pos=s.index('template<int Mode,int RegPrefetch> __global__');s=s[:pos]+copy+s[pos:];Path('compact.cu').write_text(s)
s=Path('vector.cu').read_text().replace('typename Mma::Operator::Policy>','cutlass::gemm::warp::MmaSimtPolicy<cutlass::MatrixShape<4,8>,cutlass::layout::RowMajorInterleaved<2>,cutlass::gemm::GemmShape<1,1,1>>>').replace('using IC=typename Mma::Operator::IteratorC;','using IC=typename Warp::IteratorC;')
Path('vector_lane1.cu').write_text(s)
