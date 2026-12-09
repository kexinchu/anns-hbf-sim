from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-layout-2026-11-20')
old=Path('/home/kec23008/hbf-gemm-async-2026-11-20')
original=(old/'vector.cu').read_text()
for stride in [8,12,16]:
 s=original.replace('__launch_bounds__(128,3)','__launch_bounds__(128,4)')
 s=s.replace('64*12','64*'+str(stride)).replace('128*12','128*'+str(stride)).replace('row*12','row*'+str(stride)).replace('r*12','r*'+str(stride)).replace('Major(12)','Major('+str(stride)+')')
 (p/f'v{stride}.cu').write_text(s)
 # Hoist vector-copy lane addresses and predicates outside the K loop.
 start=s.index('template<int Mode> __device__');end=s.index('template<int Mode,int RegPrefetch> __global__',start)
 copy=r'''
struct CopyState {const float *qa,*xb;unsigned sa,sb;int za,zb,zc;};
template<int Mode> __device__ __forceinline__ void copy_state(CopyState const& c,int stage){
 unsigned a=c.sa+stage*64*STRIDE*4,b=c.sb+stage*128*STRIDE*4;
 if constexpr(Mode==0){
  *reinterpret_cast<float4*>(__cvta_shared_to_generic(a))=c.za?*reinterpret_cast<const float4*>(c.qa):make_float4(0,0,0,0);
  *reinterpret_cast<float4*>(__cvta_shared_to_generic(b))=c.zb?*reinterpret_cast<const float4*>(c.xb):make_float4(0,0,0,0);
  *reinterpret_cast<float4*>(__cvta_shared_to_generic(b+64*STRIDE*4))=c.zc?*reinterpret_cast<const float4*>(c.xb+12800):make_float4(0,0,0,0);
 } else {
  asm volatile("{ .reg .u64 g; .reg .u32 d; cp.async.ca.shared.global [%0], [%2], 16, %4; cp.async.ca.shared.global [%1], [%3], 16, %5; add.u64 g,%3,51200; add.u32 d,%1,OFFSET; cp.async.ca.shared.global [d], [g], 16, %6; cp.async.commit_group; }"::"r"(a),"r"(b),"l"(c.qa),"l"(c.xb),"r"(c.za),"r"(c.zb),"r"(c.zc):"memory");
 }
}
'''.replace('STRIDE',str(stride)).replace('OFFSET',str(64*stride*4))
 s=s[:start]+copy+s[end:]
 anchor='typename Mma::FragmentC accum;'
 init=f'''int row=tid/2,kk=(tid%2)*4;
 CopyState cs{{q+(LL)row*200+kk,x+(LL)row*200+kk,(unsigned)__cvta_generic_to_shared(shared.main.A[0]+row*{stride}+kk),(unsigned)__cvta_generic_to_shared(shared.main.B[0]+row*{stride}+kk),row<mv?16:0,row<nv?16:0,row+64<nv?16:0}};
 '''
 s=s.replace(anchor,init+anchor)
 s=s.replace('copy_tile<Mode>(shared,0,0,q,x,mv,nv);','copy_state<Mode>(cs,0);cs.qa+=8;cs.xb+=8;')
 s=s.replace('if(tile<24)copy_tile<Mode>(shared,stage^1,tile+1,q,x,mv,nv);','if(tile<24){copy_state<Mode>(cs,stage^1);cs.qa+=8;cs.xb+=8;}')
 s=s.replace('copy_tile<Mode>(shared,stage,tile,q,x,mv,nv);','copy_state<Mode>(cs,stage);cs.qa+=8;cs.xb+=8;')
 (p/f'h{stride}.cu').write_text(s)
# Reuse identical endpoint and correctness harness, with a new artifact directory.
 for name in []:pass
for name in ['experiment.py','test_kernels.py','profile.py','metrics.py']:
 s=(old/name).read_text().replace(str(old),str(p))
 if name=='experiment.py':s=s.replace("libasync.so","libh12.so")
 (p/name).write_text(s)
