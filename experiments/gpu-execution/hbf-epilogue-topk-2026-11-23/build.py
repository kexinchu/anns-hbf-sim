from pathlib import Path
import subprocess,hashlib
P=Path(__file__).resolve().parent
E=Path('/home/kec23008/miniconda3/envs/gpu-anns')
s=Path('/home/kec23008/hbf-gemm-issue-2026-11-20/cache.cu').read_text()
s=s.replace('#include <math_constants.h>','#include <math_constants.h>\n#include <faiss/gpu/utils/Select.cuh>\n#include <raft/matrix/detail/select_warpsort.cuh>')
start=s.index('template<int BN> __device__ void select_row')
end=s.index('template<int BM,int BN,int WM,int WN,bool Fuse>',start)
body=r'''namespace ws=raft::matrix::detail::select::warpsort;
struct MapId {const LL* ids;LL off;int nb,n;__device__ LL operator()(int i)const{return i>=0&&nb+i<n?ids[off+nb+i]:-1;}};
template<int BN> __device__ void select_row(const float* s,int row,int stride,int l,int qr,int nb,Args a){
 int lane=threadIdx.x%32,n=a.sizes[l],len=min(BN,n-nb);
 int pair=a.pairs[l*a.B+qr];LL dest=(a.pd[pair]+nb/BN)*10;
 #if FUSED_MODE==0
 faiss::gpu::WarpSelect<float,int,true,faiss::gpu::Comparator<float>,32,2,128> heap(-CUDART_INF_F,-1,10);
 int lim=len/32*32,i=lane;
 for(;i<lim;i+=32)heap.add(s[(LL)row*stride+i],i);
 if(i<len)heap.addThreadQ(s[(LL)row*stride+i],i);
 heap.reduce();
 if(lane<10){a.vals[dest+lane]=heap.warpK[0];a.out[dest+lane]=MapId{a.ids,a.off[l],nb,n}(heap.warpV[0]);}
 #else
 #if FUSED_MODE==1
 using Q=ws::warp_sort_distributed<32,false,unsigned,int>;
 #else
 using Q=ws::warp_sort_immediate<32,false,unsigned,int>;
 #endif
 Q queue(min(10,len));
 for(int i=lane;i<((len+31)/32)*32;i+=32)queue.add(i<len?cub::Traits<float>::TwiddleIn(__float_as_uint(s[(LL)row*stride+i])):Q::kDummy,i<len?i:-1);
 queue.done();queue.store(reinterpret_cast<unsigned*>(a.vals+dest),a.out+dest,[] __device__ (unsigned v){return v==Q::kDummy?__float_as_uint(-CUDART_INF_F):cub::Traits<float>::TwiddleOut(v);},MapId{a.ids,a.off[l],nb,n});
 if(lane>=len&&lane<10){a.vals[dest+lane]=-CUDART_INF_F;a.out[dest+lane]=-1;}
 #endif
}
'''
s=s[:start]+body+s[end:]
# Only instantiate unchanged cfg1; avoid compiling unused tile families.
a=s.index('extern "C" int launch(int cfg');b=s.index('extern "C" int select_launch',a)
s=s[:a]+'''extern "C" int launch(int cfg,int mode,int nt,Args* a,void* stream){if(cfg!=1)return -1;return launch_impl<64,128,32,64>(mode,nt,*a,(cudaStream_t)stream);}
'''+s[b:]
(P/'fused.cu').write_text(s)
for mode,name in enumerate(['faiss','distributed','immediate']):
 cmd=[str(E/'bin/nvcc'),'-std=c++17','-O3','-arch=sm_86','--extended-lambda','--expt-relaxed-constexpr','-Xcompiler=-fPIC','-shared','-Xptxas=-v','-DFUSED_MODE='+str(mode),'-I/home/kec23008/third_party/cutlass-v3.9.2/include','-I/home/kec23008/hbf-official-topk-2026-11-20/faiss-src','-I'+str(E/'include'),str(P/'fused.cu'),'-o',str(P/('lib'+name+'.so')),'-L'+str(E/'lib'),'-lcuvs','-lraft','-lrmm','-Xlinker','-rpath','-Xlinker',str(E/'lib')]
 cmd[1:1]=['-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE','-I'+str(E/'include/rapids')]
 (P/('build_'+name+'.command')).write_text(repr(cmd))
 with (P/('build_'+name+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('BUILT',name,flush=True)
