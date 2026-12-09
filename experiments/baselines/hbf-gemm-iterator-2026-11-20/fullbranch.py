from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-iterator-2026-11-20')
s=(p/'countAB.cu').read_text()
s=s.replace(' CUTLASS_DEVICE void load(Fragment& frag){',''' CUTLASS_DEVICE void load(Fragment& frag){
  if(count==N){
   #pragma unroll
   for(int j=0;j<N;j++)cutlass::arch::global_load<float,4>(frag[j],ptr+j*3200,true);
   return;
  }
''')
(p/'fullAB.cu').write_text(s)
