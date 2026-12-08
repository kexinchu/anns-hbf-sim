from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-iterator-2026-11-20')
old=Path('/home/kec23008/hbf-gemm-layout-2026-11-20')
source=Path('/home/kec23008/hbf-gemm-async-2026-11-20/baseline.cu').read_text()
iterator=r'''
template<class Old,bool IsA,int Kind> struct FixedIterator {
 using Element=float;using Fragment=typename Old::Fragment;using Params=typename Old::Params;
 static constexpr int N=Fragment::kElements;
 const float* ptr;unsigned mask;int count;bool valid[N];
 CUTLASS_DEVICE FixedIterator(Params const&,float* base,cutlass::MatrixCoord extent,int tid,cutlass::MatrixCoord offset){
  int row=tid/8+(IsA?offset.row():offset.column());int k=tid%8+(IsA?offset.column():offset.row());
  ptr=base+(long long)row*200+k;int bound=IsA?extent.row():extent.column();
  if constexpr(Kind==0){mask=0;
   #pragma unroll
   for(int j=0;j<N;j++)if(row+j*16<bound)mask|=1u<<j;
  }else if constexpr(Kind==1){count=max(0,min(N,(bound-row+15)/16));}
  else {
   #pragma unroll
   for(int j=0;j<N;j++)valid[j]=row+j*16<bound;
  }
 }
 CUTLASS_DEVICE FixedIterator& operator++(){ptr+=8;return *this;}
 CUTLASS_DEVICE void clear_mask(bool enable=true){
  if constexpr(Kind==0){if(enable)mask=0;}
  else if constexpr(Kind==1){if(enable)count=0;}
  else {
   #pragma unroll
   for(int j=0;j<N;j++)valid[j]=valid[j]&&!enable;
  }
 }
 CUTLASS_DEVICE void load(Fragment& frag){
  #pragma unroll
  for(int j=0;j<N;j++){
   bool pred;
   if constexpr(Kind==0)pred=(mask&(1u<<j))!=0;
   else if constexpr(Kind==1)pred=j<count;
   else pred=valid[j];
   cutlass::arch::global_load<float,4>(frag[j],ptr+j*3200,pred);
  }
 }
};
'''
for name,kind,a,b in [('maskA',0,True,False),('maskB',0,False,True),('maskAB',0,True,True),('countAB',1,True,True),('boolAB',2,True,True)]:
 s=source.replace('template<int BM,int BN,int WM,int WN> struct Config',iterator+'\ntemplate<int BM,int BN,int WM,int WN> struct Config')
 alias='using Original=typename Def::Mma;'
 alias+=f'using IA='+ (f'FixedIterator<typename Original::IteratorA,true,{kind}>;' if a else 'typename Original::IteratorA;')
 alias+=f'using IB='+ (f'FixedIterator<typename Original::IteratorB,false,{kind}>;' if b else 'typename Original::IteratorB;')
 alias+='using Mma=cutlass::gemm::threadblock::MmaPipelined<typename Original::Shape,IA,typename Original::SmemIteratorA,IB,typename Original::SmemIteratorB,typename Original::ElementC,typename Original::LayoutC,typename Original::Policy>;'
 s=s.replace('using Mma=typename Def::Mma;',alias)
 start=s.index('extern "C" int launch(int cfg');end=s.index('extern "C" int select_launch',start)
 s=s[:start]+'''extern "C" int launch(int cfg,int mode,int nt,Args*a,void*stream){return launch_impl<64,128,32,64>(mode,nt,*a,(cudaStream_t)stream);}\n'''+s[end:]
 (p/(name+'.cu')).write_text(s)
for name in ['experiment.py','test_kernels.py']:
 s=(old/name).read_text().replace(str(old),str(p))
 if name=='experiment.py':s=s.replace('libh12.so','libmaskAB.so')
 (p/name).write_text(s)
