from pathlib import Path
P=Path(__file__).resolve().parent
root=P.parent
s=(root/'hbf-gemm-issue-2026-11-20/cache.cu').read_text()
old='struct Args {const float *x,*q;float *scores,*vals;LL *out;const LL *sizes,*off,*ids,*tasks,*pd,*qp,*sp;const int *count,*pairs,*ms,*ns;int B;};'
new='struct Args {const float *x,*q;float *scores,*vals;LL *out;const LL *sizes,*off;const unsigned *ids;const LL *tasks,*pd,*qp,*sp;const int *count,*pairs,*ms,*ns;int B;const float *factors,*cd;long long base;int probes,gs,ng;};'
assert old in s;s=s.replace(old,new).replace('200','224').replace('mma(25,','mma(28,')
s=s.replace('pairs[l*B+r]/256','pairs[l*B+r]/512')
oldstore='a.scores[a.sp[l]+(LL)(mb+r)*a.ns[l]+nb+c]=shared.score[i];'
newstore='{LL idx=a.base+a.off[l]+nb+c;int qi=a.pairs[l*a.B+mb+r]/a.probes;a.scores[a.sp[l]+(LL)(mb+r)*a.ns[l]+nb+c]=-(a.factors[2*idx]+a.cd[(LL)qi*4096+l]+a.factors[2*idx+1]*shared.score[i]);}'
assert oldstore in s;s=s.replace(oldstore,newstore)
# Only instantiate the two viable query tiles. No fused custom selection.
a=s.index('template<int BM,int BN,int WM,int WN> int launch_impl')
s=s[:a]+'''template<int BM,int BN,int WM,int WN> int launch_impl(int nt,Args a,cudaStream_t st){using C=Config<BM,BN,WM,WN>;int bytes=sizeof(typename C::Storage);static bool configured=false;if(!configured){cudaFuncSetAttribute(cutlass_grouped<BM,BN,WM,WN,false>,cudaFuncAttributePreferredSharedMemoryCarveout,50);cudaFuncSetAttribute(cutlass_grouped<BM,BN,WM,WN,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);configured=true;}cutlass_grouped<BM,BN,WM,WN,false><<<nt,C::Threads,bytes,st>>>(a);return cudaGetLastError();}
extern "C" int launch(int cfg,int mode,int nt,Args* a,void* stream){if(cfg==0)return launch_impl<32,128,16,64>(nt,*a,(cudaStream_t)stream);return launch_impl<64,128,32,64>(nt,*a,(cudaStream_t)stream);}
extern "C" int pack_launch(const float*q,float*qg,const int*c,const int*p,const int*m,const LL*qp,int B,void*st){pack_queries<<<4096,256,0,(cudaStream_t)st>>>(q,qg,c,p,m,qp,B);return cudaGetLastError();}
'''
(P/'decoded_gemm.cu').write_text(s)
sel='''#include <cuda_runtime.h>
#include <raft/matrix/detail/select_warpsort.cuh>
using LL=long long;
'''+new+'''
namespace ws=raft::matrix::detail::select::warpsort;
struct MapId {const unsigned* ids;LL off;int n;__device__ LL operator()(int i)const{return i>=0&&i<n?ids[off+i]:-1;}};
__global__ void local32(Args a){int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.tasks[mid]<=task)lo=mid;else hi=mid;}int l=lo,qr=(task-a.tasks[l])*4+threadIdx.x/32,lane=threadIdx.x%32;bool valid=qr<a.count[l];int n=a.sizes[l];LL src=a.sp[l]+(LL)qr*n;int qi=valid?a.pairs[l*a.B+qr]/a.probes:0;LL dest=((LL)qi*(a.ng+1)+1+l-a.gs)*32;
using Q=ws::warp_sort_distributed<32,false,unsigned,int>;Q queue(32);for(int i=lane;i<((n+31)/32)*32;i+=32)queue.add(valid&&i<n?cub::Traits<float>::TwiddleIn(__float_as_uint(a.scores[src+i])):Q::kDummy,valid&&i<n?i:-1);queue.done();if(valid)queue.store(reinterpret_cast<unsigned*>(a.vals+dest),a.out+dest,cub::Traits<float>::TwiddleOut,MapId{a.ids,a.base+a.off[l],n});}
extern "C" int local_select(int nt,Args*a,void*s){local32<<<nt,128,0,(cudaStream_t)s>>>(*a);return cudaGetLastError();}
'''
(P/'decoded_select.cu').write_text(sel)
a=(root/'hbf-official-topk-2026-11-20/cuvs_api.cu').read_text().replace('8ULL<<30','64ULL<<20').replace('int cols,int algo','int cols,int k,int algo').replace('(v,rows,10)','(v,rows,k)').replace('(i,rows,10)','(i,rows,k)')
(P/'selection_api.cu').write_text(a)
