from pathlib import Path
s=Path('compact.cu').read_text();start=s.index('  typename Warp::FragmentA af[2]');end=s.index('  if constexpr(Mode==2)asm volatile',start)
new='''  typename Warp::FragmentA af[2];typename Warp::FragmentB bf[2];
  if constexpr(RegPrefetch==1||RegPrefetch==2){wa.load(af[0]);++wa;}
  if constexpr(RegPrefetch==1||RegPrefetch==3){wb.load(bf[0]);++wb;}
  #pragma unroll
  for(int k=0;k<8;k++){
   if constexpr(RegPrefetch==1){if(k<7){wa.load(af[(k+1)%2]);wb.load(bf[(k+1)%2]);++wa;++wb;}warp_mma(accum,af[k%2],bf[k%2],accum);}
   else if constexpr(RegPrefetch==2){if(k<7){wa.load(af[(k+1)%2]);++wa;}wb.load(bf[0]);++wb;warp_mma(accum,af[k%2],bf[0],accum);}
   else if constexpr(RegPrefetch==3){if(k<7){wb.load(bf[(k+1)%2]);++wb;}wa.load(af[0]);++wa;warp_mma(accum,af[0],bf[k%2],accum);}
   else {wa.load(af[0]);wb.load(bf[0]);++wa;++wb;warp_mma(accum,af[0],bf[0],accum);}
  }
'''
s=s[:start]+new+s[end:];s=s.replace('case 5:return launch_one<2,1>(nt,*a,(cudaStream_t)st);','case 5:return launch_one<2,1>(nt,*a,(cudaStream_t)st);case 6:return launch_one<2,2>(nt,*a,(cudaStream_t)st);case 7:return launch_one<2,3>(nt,*a,(cudaStream_t)st);')
Path('one_sided.cu').write_text(s)
