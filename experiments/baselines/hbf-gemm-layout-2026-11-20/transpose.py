from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-layout-2026-11-20')
s0=Path('/home/kec23008/hbf-gemm-async-2026-11-20/async.cu').read_text()
for size in [2,4]:
 s=s0
 a=s.index('template<int Mode> __device__');b=s.index('template<int Mode,int RegPrefetch> __global__',a)
 lanes=8//size;rows=128//lanes
 code=f'''template<int Mode> __device__ __forceinline__ void copy_tile(Shared& shared,int stage,int tile,const float*q,const float*x,int mv,int nv){{
 int row=threadIdx.x/{lanes},k=(threadIdx.x%{lanes})*{size};
 '''
 for operand,src,valid,n,stride in [('A','q','mv',64,68),('B','x','nv',128,132)]:
  zero='make_float2(0,0)' if size==2 else 'make_float4(0,0,0,0)'
  code+=f'''\n#pragma unroll
 for(int j=0;j<{n//rows};j++){{int r=row+j*{rows};const float*src={src}+(LL)r*200+tile*8+k;
 float{size} v=r<{valid}?*reinterpret_cast<const float{size}*>(src):{zero};
 '''
  for z,c in enumerate('xyzw'[:size]):code+=f'shared.main.{operand}[stage][(k+{z})*{stride}+r]=v.{c};\n'
  code+='}\n'
 code+='}\n'
 # Keep only synchronous modes; mode 2 otherwise requires async semantics.
 s=s[:a]+code+s[b:]
 (p/f't{size}.cu').write_text(s)
