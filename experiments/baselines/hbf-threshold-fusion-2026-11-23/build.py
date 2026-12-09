from pathlib import Path
import subprocess
P=Path(__file__).resolve().parent;E=Path('/home/kec23008/miniconda3/envs/gpu-anns')
s=Path('/home/kec23008/hbf-gemm-issue-2026-11-20/cache.cu').read_text()
s=s.replace('#include <math_constants.h>','#include <math_constants.h>\n#include <raft/matrix/detail/select_warpsort.cuh>')
s=s.replace('int B;};','int B;const float* thresholds;int* kept;int* overflow;int capacity;};')
start=s.index('template<int BN> __device__ void select_row');end=s.index('template<int BM,int BN,int WM,int WN,bool Fuse>',start)
s=s[:start]+r'''template<int BN> __device__ void select_row(const float* s,int row,int stride,int l,int qr,int nb,Args a){
 int lane=threadIdx.x%32,q=a.pairs[l*a.B+qr]/256;float tau=a.thresholds[q];
 for(int j=lane;j<BN;j+=32){
  bool valid=nb+j<a.sizes[l];float v=valid?s[(LL)row*stride+j]:-CUDART_INF_F;
  bool pass=valid&&v>=tau;unsigned mask=__ballot_sync(0xffffffff,pass);int total=__popc(mask);
  if(total){int begin=0;if(lane==0)begin=atomicAdd(a.kept+q,total);begin=__shfl_sync(0xffffffff,begin,0);
   if(pass){int slot=begin+__popc(mask&((1u<<lane)-1));if(slot<a.capacity){a.vals[(LL)q*a.capacity+slot]=v;a.out[(LL)q*a.capacity+slot]=a.ids[a.off[l]+nb+j];}else atomicExch(a.overflow,1);}
  }
 }
}
'''+s[end:]
s=s.replace('cutlass_grouped','cutlass_filter')
a=s.index('extern "C" int launch(int cfg');z=s.index('extern "C" int select_launch',a)
s=s[:a]+'''extern "C" int launch(int cfg,int mode,int nt,Args* a,void* stream){if(cfg!=1)return -1;return launch_impl<64,128,32,64>(mode,nt,*a,(cudaStream_t)stream);}
'''+s[z:]
s+=r'''
namespace ws=raft::matrix::detail::select::warpsort;
struct OutputId {const LL* ids;LL base;__device__ LL operator()(int i)const{return i>=0?ids[base+i]:-1;}};
__global__ void final_select(const float* vals,const LL* ids,const int* counts,int capacity,float* outv,LL* outi){
 int q=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32,n=min(counts[q],capacity);
 using Q=ws::warp_sort_distributed<32,false,unsigned,int>;Q queue(10);
 for(int j=lane;j<((n+31)/32)*32;j+=32)queue.add(j<n?cub::Traits<float>::TwiddleIn(__float_as_uint(vals[(LL)q*capacity+j])):Q::kDummy,j<n?j:-1);
 queue.done();queue.store(reinterpret_cast<unsigned*>(outv+q*10),outi+q*10,cub::Traits<float>::TwiddleOut,OutputId{ids,(LL)q*capacity});
}
extern "C" int finish(const float*v,const LL*i,const int*c,int capacity,float*ov,LL*oi,void*st){final_select<<<512,128,0,(cudaStream_t)st>>>(v,i,c,capacity,ov,oi);return cudaGetLastError();}
__global__ void count_scores(Args a){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.qp[mid]<=task)lo=mid;else hi=mid;}int l=lo,r=task-a.qp[l],q=a.pairs[l*a.B+r]/256;int n=0;
 for(int j=threadIdx.x;j<a.sizes[l];j+=blockDim.x)n+=a.scores[a.sp[l]+(LL)r*a.ns[l]+j]>=a.thresholds[q];
 for(int z=16;z;z/=2)n+=__shfl_down_sync(0xffffffff,n,z);
 if(threadIdx.x%32==0)atomicAdd(a.kept+q,n);
}
extern "C" int count_all(int rows,Args*a,void*st){count_scores<<<rows,128,0,(cudaStream_t)st>>>(*a);return cudaGetLastError();}
__global__ void filter_scores(Args a){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(a.qp[mid]<=task)lo=mid;else hi=mid;}
 int l=lo,r=task-a.qp[l],q=a.pairs[l*a.B+r]/256,lane=threadIdx.x%32;float tau=a.thresholds[q];
 for(int j=threadIdx.x;j<((a.sizes[l]+127)/128)*128;j+=128){
  bool valid=j<a.sizes[l];float v=valid?a.scores[a.sp[l]+(LL)r*a.ns[l]+j]:-CUDART_INF_F;bool pass=valid&&v>=tau;unsigned mask=__ballot_sync(0xffffffff,pass);int total=__popc(mask);
  if(total){int begin=0;if(lane==0)begin=atomicAdd(a.kept+q,total);begin=__shfl_sync(0xffffffff,begin,0);if(pass){int slot=begin+__popc(mask&((1u<<lane)-1));if(slot<a.capacity){a.vals[(LL)q*a.capacity+slot]=v;a.out[(LL)q*a.capacity+slot]=a.ids[a.off[l]+j];}else atomicExch(a.overflow,1);}}
 }
}
extern "C" int post_filter(int rows,Args*a,void*st){filter_scores<<<rows,128,0,(cudaStream_t)st>>>(*a);return cudaGetLastError();}
'''
(P/'filter.cu').write_text(s)
cmd=[str(E/'bin/nvcc'),'-std=c++17','-O3','-arch=sm_86','--extended-lambda','--expt-relaxed-constexpr','-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE','-Xcompiler=-fPIC','-shared','-Xptxas=-v','-I'+str(E/'include/rapids'),'-I/home/kec23008/third_party/cutlass-v3.9.2/include','-I'+str(E/'include'),str(P/'filter.cu'),'-o',str(P/'libfilter.so'),'-L'+str(E/'lib'),'-lcuvs','-lraft','-lrmm','-Xlinker','-rpath','-Xlinker',str(E/'lib')]
(P/'build.command').write_text(repr(cmd))
with (P/'build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
print('BUILD_COMPLETE',flush=True)
