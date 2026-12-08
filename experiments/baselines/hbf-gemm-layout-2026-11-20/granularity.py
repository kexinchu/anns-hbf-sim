from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-layout-2026-11-20')
s0=Path('/home/kec23008/hbf-gemm-async-2026-11-20/vector.cu').read_text()
for size,stride in [(4,9),(8,10)]:
 lanes=32//size;rows=128//lanes;words=size//4
 s=s0.replace('__launch_bounds__(128,3)','__launch_bounds__(128,4)')
 s=s.replace('64*12',f'64*{stride}').replace('128*12',f'128*{stride}').replace('Major(12)',f'Major({stride})')
 a=s.index('template<int Mode> __device__');b=s.index('template<int Mode,int RegPrefetch> __global__',a)
 code=f'''template<int Mode> __device__ __forceinline__ void copy_tile(Shared& shared,int stage,int tile,const float*q,const float*x,int mv,int nv){{
 int row=threadIdx.x/{lanes},k=(threadIdx.x%{lanes})*{words};
 '''
 for operand,src,valid,n in [('A','q','mv',64),('B','x','nv',128)]:
  typ='float' if size==4 else 'float2';zero='0.f' if size==4 else 'make_float2(0,0)'
  code+=f'''\n#pragma unroll
 for(int j=0;j<{n//rows};j++){{int r=row+j*{rows};const float*src={src}+(LL)r*200+tile*8+k;float*dst=shared.main.{operand}[stage]+r*{stride}+k;
 if constexpr(Mode==0)*reinterpret_cast<{typ}*>(dst)=r<{valid}?*reinterpret_cast<const {typ}*>(src):{zero};
 else{{unsigned d=__cvta_generic_to_shared(dst);int bytes=r<{valid}?{size}:0;asm volatile("cp.async.ca.shared.global [%0], [%1], {size}, %2;"::"r"(d),"l"(src),"r"(bytes):"memory");}}}}
 '''
 code+='if constexpr(Mode>0)asm volatile("cp.async.commit_group;":::"memory");}\n'
 (p/f'g{size}.cu').write_text(s[:a]+code+s[b:])
