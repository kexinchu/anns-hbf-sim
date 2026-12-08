// Adapted from audited anns-smalln-pipeline-2026-11-20/t2i/extra.cu
// warp top-10: 128 values per warp, followed by the identical hierarchical
// selection on local winners. GEMM is FP32 cuBLAS, TF32 disabled by caller.
#include <cuda_runtime.h>
#define INF __int_as_float(0x7f800000)
__device__ void select10(float* v,long long* ids,float* out,long long* oi,int lane){
 for(int k=0;k<10;k++){
  float best=INF;long long bi=0x7fffffffffffffffLL;
  for(int j=0;j<4;j++)if(v[j]<best||(v[j]==best&&ids[j]<bi)){best=v[j];bi=ids[j];}
  for(int z=16;z;z/=2){float bv=__shfl_down_sync(0xffffffff,best,z);long long bz=__shfl_down_sync(0xffffffff,bi,z);if(bv<best||(bv==best&&bz<bi)){best=bv;bi=bz;}}
  best=__shfl_sync(0xffffffff,best,0);bi=__shfl_sync(0xffffffff,bi,0);
  if(lane==0){out[k]=best;oi[k]=bi;}
  for(int j=0;j<4;j++)if(ids[j]==bi)v[j]=INF;
 }
}
extern "C" __global__ void score_select(const float* dot,const float* qnorm,const float* xnorm,
 const long long* pages,const unsigned int* labels,const unsigned char* allowed,
 float* out,long long* oi,int nv,int nlist,int nt){
 int tile=blockIdx.x,q=blockIdx.y,lane=threadIdx.x;float v[4];long long ids[4];
 for(int j=0;j<4;j++){int i=tile*128+lane+j*32;ids[j]=i<nv?pages[i/2]*2+i%2:0x7fffffffffffffffLL;
 v[j]=i<nv&&allowed[(long long)q*nlist+labels[ids[j]]]?fmaxf(0.0f,qnorm[q]+xnorm[i]-2.0f*dot[(long long)q*nv+i]):INF;}
 long long dest=((long long)q*nt+tile)*10;select10(v,ids,out+dest,oi+dest,lane);
}
extern "C" __global__ void merge_select(const float* values,const long long* ids,float* out,long long* oi,int n,int nt){
 int tile=blockIdx.x,q=blockIdx.y,lane=threadIdx.x;float v[4];long long ix[4];
 for(int j=0;j<4;j++){int i=tile*128+lane+j*32;ix[j]=i<n?ids[(long long)q*n+i]:0x7fffffffffffffffLL;v[j]=i<n?values[(long long)q*n+i]:INF;}
 long long dest=((long long)q*nt+tile)*10;select10(v,ix,out+dest,oi+dest,lane);
}
