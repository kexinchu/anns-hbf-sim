from pathlib import Path
s=Path('baseline.cu').read_text()
s=s.replace('#include <math_constants.h>', '#include <math_constants.h>\n#include <cub/block/block_radix_sort.cuh>\n#ifndef MINBLOCKS\n#define MINBLOCKS 4\n#endif\n#ifndef DIRECT\n#define DIRECT 1\n#endif')
s=s.replace('((Config<BM,BN,WM,WN>::Threads==256)?2:4)', '((Config<BM,BN,WM,WN>::Threads==256)?2:MINBLOCKS)')
start=s.index(' for(int stripe=0;stripe<BM;stripe+=16)')
s=s[:start]+''' if constexpr(!Fuse && DIRECT){
  #pragma unroll
  for(int im=0;im<IC::Iterations::kRow;im++){
   #pragma unroll
   for(int m=0;m<Policy::LaneMmaShape::kM;m++){
    int r=wr*WM+lc.row()*Policy::LaneMmaShape::kM+im*IC::Delta::kRow+m;
    #pragma unroll
    for(int in=0;in<IC::Iterations::kColumn;in++){
     #pragma unroll
     for(int n=0;n<Policy::LaneMmaShape::kN;n++){
      int c=wc*WN+lc.column()*Policy::LaneMmaShape::kN+in*IC::Delta::kColumn+n;
      int ix=(in+IC::Iterations::kColumn*(m+im*Policy::LaneMmaShape::kM))*Policy::LaneMmaShape::kN+n;
      if(mb+r<a.ms[l]&&nb+c<a.ns[l])a.scores[a.sp[l]+(LL)(mb+r)*a.ns[l]+nb+c]=accum[ix];
     }
    }
   }
  }
  return;
 }
'''+s[start:]
s=s.replace('case 5:return launch_impl<64,128,16,64>(mode,nt,*a,st);', '''case 5:return launch_impl<64,128,16,64>(mode,nt,*a,st);case 6:return launch_impl<32,64,16,32>(mode,nt,*a,st);case 7:return launch_impl<64,64,32,32>(mode,nt,*a,st);case 8:return launch_impl<16,128,16,32>(mode,nt,*a,st);case 9:return launch_impl<64,128,16,32>(mode,nt,*a,st);''')
Path('optimized.cu').write_text(s)
