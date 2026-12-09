// GPU build scan task table, with original query/pair ordering preserved.
extern "C" __global__ void make_scan_tasks(const long long* routes,const long long* pd,const long long* sizes,const long long* off,long long* tasks,int np,int tile){
 long long t=(long long)blockIdx.x*256+threadIdx.x;if(t>=pd[np])return;int lo=0,hi=np;while(lo+1<hi){int m=(lo+hi)/2;if(pd[m]<=t)lo=m;else hi=m;}int l=routes[lo];long long start=(t-pd[lo])*tile;long long* p=tasks+t*4;p[0]=lo/256;p[1]=off[l]+start;p[2]=min((long long)tile,sizes[l]-start);p[3]=t*10;
}
extern "C" __global__ void scan128(const float* X,const long long* xid,const float* Q,const long long* tasks,float* vals,long long* out){
 __shared__ float qs[200],ss[128];int t=threadIdx.x,lane=t%32,w=t/32;const long long* task=tasks+blockIdx.x*4;int qr=task[0],n=task[2];long long start=task[1],dest=task[3];if(t<200)qs[t]=Q[qr*200+t];__syncthreads();
 for(int i=w;i<128;i+=8){float s=0;if(i<n){for(int j=lane;j<200;j+=32)s=fmaf(X[(start+i)*200+j],qs[j],s);for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);}if(lane==0)ss[i]=i<n?s:-INFINITY;}__syncthreads();
 if(w==0){float v[4];int ix[4];for(int j=0;j<4;j++){ix[j]=lane+j*32;v[j]=ss[ix[j]];}for(int k=0;k<10;k++){float best=-INFINITY;int bi=2147483647;for(int j=0;j<4;j++)if(v[j]>best||(v[j]==best&&ix[j]<bi)){best=v[j];bi=ix[j];}for(int z=16;z;z/=2){float bv=__shfl_down_sync(0xffffffff,best,z);int bz=__shfl_down_sync(0xffffffff,bi,z);if(bv>best||(bv==best&&bz<bi)){best=bv;bi=bz;}}bi=__shfl_sync(0xffffffff,bi,0);best=__shfl_sync(0xffffffff,best,0);if(lane==0){vals[dest+k]=best;out[dest+k]=bi<n?xid[start+bi]:-1;}for(int j=0;j<4;j++)if(ix[j]==bi)v[j]=-INFINITY;}}
}
extern "C" __global__ void pack_exact(const float* Q,const int* count,const int* pairs,const long long* qo,float* qg,int B){int l=blockIdx.x;for(int i=threadIdx.x;i<count[l]*200;i+=256)qg[qo[l]*200+i]=Q[(long long)(pairs[l*B+i/200]/256)*200+i%200];}
extern "C" __global__ void select_exact(const float* scores,const long long* so,const int* counts,const int* pairs,const long long* sizes,const long long* off,const long long* ids,const long long* tasks,const long long* pd,float* vals,long long* out,int B){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int m=(lo+hi)/2;if(tasks[m]<=task)lo=m;else hi=m;}int l=lo,nt=(sizes[l]+127)/128,local=task-tasks[l],rr=local/nt,base=(local%nt)*128,lane=threadIdx.x;int pair=pairs[l*B+rr];long long dest=(pd[pair]+base/128)*10;float v[4];int ix[4];for(int j=0;j<4;j++){ix[j]=base+lane+j*32;v[j]=ix[j]<sizes[l]?scores[so[l]+(long long)rr*sizes[l]+ix[j]]:-INFINITY;}
 for(int k=0;k<10;k++){float best=-INFINITY;int bi=2147483647;for(int j=0;j<4;j++)if(v[j]>best||(v[j]==best&&ix[j]<bi)){best=v[j];bi=ix[j];}for(int z=16;z;z/=2){float bv=__shfl_down_sync(0xffffffff,best,z);int bz=__shfl_down_sync(0xffffffff,bi,z);if(bv>best||(bv==best&&bz<bi)){best=bv;bi=bz;}}bi=__shfl_sync(0xffffffff,bi,0);best=__shfl_sync(0xffffffff,best,0);if(lane==0){vals[dest+k]=best;out[dest+k]=bi<sizes[l]?ids[off[l]+bi]:-1;}for(int j=0;j<4;j++)if(ix[j]==bi)v[j]=-INFINITY;}
}
#include <cub/block/block_reduce.cuh>
struct PairMin { __device__ unsigned long long operator()(unsigned long long a,unsigned long long b)const{return a<b?a:b;} };
__device__ unsigned long long makekey(float v,int i){unsigned b=__float_as_uint(v);b=(b&0x80000000u)?~b:(b^0x80000000u);return ((unsigned long long)b<<32)|(unsigned)i;}
__device__ void top1024(const float* s,const long long* ids,long long base,long long n,long long dest,float* vals,long long* out){
 typedef cub::BlockReduce<unsigned long long,256> Reduce;__shared__ typename Reduce::TempStorage temp;__shared__ unsigned long long chosen;unsigned long long v[4];float sv[4];int t=threadIdx.x;
 for(int j=0;j<4;j++){int i=base+t+j*256;sv[j]=i<n?s[i]:-INFINITY;v[j]=makekey(-sv[j],i);}
 for(int k=0;k<10;k++){unsigned long long best=v[0];for(int j=1;j<4;j++)if(v[j]<best)best=v[j];unsigned long long win=Reduce(temp).Reduce(best,PairMin());if(t==0)chosen=win;__syncthreads();for(int j=0;j<4;j++)if(v[j]==chosen){int i=(unsigned)v[j];vals[dest+k]=sv[j];out[dest+k]=i<n?ids[i]:-1;v[j]=~0ULL;}__syncthreads();}
}
extern "C" __global__ void select_scores1024(const float* scores,const int* gl,const int* counts,const int* pairs,const long long* sizes,const long long* off,const long long* ids,const long long* pd,float* vals,long long* out,int B,int M,int N){int gr=blockIdx.x,rr=blockIdx.y,l=gl[gr],tile=blockIdx.z,base=tile*1024;if(rr>=counts[l]||base>=sizes[l])return;int pair=pairs[l*B+rr];top1024(scores+((long long)gr*M+rr)*N,ids+off[l],base,sizes[l],(pd[pair]+tile)*10,vals,out);}
extern "C" __global__ void select_exact1024(const float* scores,const long long* so,const int* counts,const int* pairs,const long long* sizes,const long long* off,const long long* ids,const long long* tasks,const long long* pd,float* vals,long long* out,int B){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int m=(lo+hi)/2;if(tasks[m]<=task)lo=m;else hi=m;}int l=lo,nt=(sizes[l]+1023)/1024,local=task-tasks[l],rr=local/nt,tile=local%nt;int pair=pairs[l*B+rr];top1024(scores+so[l]+(long long)rr*sizes[l],ids+off[l],tile*1024,sizes[l],(pd[pair]+tile)*10,vals,out);
}
