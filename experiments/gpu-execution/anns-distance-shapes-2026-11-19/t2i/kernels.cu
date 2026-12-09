#include <cuda_runtime.h>
#define INFINITY (1.0f/0.0f)
extern "C" __global__ void group(const long long* routes,int* count,int* pairs,int B){int i=blockIdx.x*256+threadIdx.x;if(i<B*256){int l=routes[i];int p=atomicAdd(count+l,1);pairs[l*B+p]=i;}}
extern "C" __global__ void classify(const int* count,const long long* sizes,int* bids,int* slots,int* bc,int L){int l=blockIdx.x*256+threadIdx.x;if(l<L){int m=count[l],e=0;while((1<<e)<m)e++;int b=e*40+(sizes[l]+511)/512; bids[l]=m?b:-1;if(m)slots[l]=atomicAdd(bc+b,1);}}
extern "C" __global__ void prepare(const float* q,const float* x,const int* counts,const int* pairs,const int* bids,const int* slots,const long long* off,const long long* qo,const long long* so,const int* bo,float* qg,float* scores,unsigned long long* xp,unsigned long long* qp,unsigned long long* sp,int* gl,int B){int l=blockIdx.x,b=bids[l];if(b<0)return;int m=1<<(b/40),n=(b%40)*512,g=slots[l],z=bo[b]+g;long long qs=qo[b]+(long long)g*m*200,ss=so[b]+(long long)g*m*n;if(threadIdx.x==0){xp[z]=(unsigned long long)(x+off[l]*200);qp[z]=(unsigned long long)(qg+qs);sp[z]=(unsigned long long)(scores+ss);gl[z]=l;}for(int i=threadIdx.x;i<m*200;i+=256){int r=i/200; qg[qs+i]=r<counts[l]?q[(long long)(pairs[l*B+r]/256)*200+i%200]:0;}}
extern "C" __global__ void select_scores(const float* scores,const int* gl,const int* counts,const int* pairs,const long long* sizes,const long long* off,const long long* ids,const long long* pd,float* vals,long long* out,int B,int M,int N){int gr=blockIdx.x,rr=blockIdx.y,l=gl[gr],tile=blockIdx.z,base=tile*128,t=threadIdx.x,lane=t%32,w=t/32;if(rr>=counts[l]||base>=sizes[l])return;int pair=pairs[l*B+rr];long long dest=(pd[pair]+tile)*10;float v[4];int ix[4];for(int j=0;j<4;j++){int c=lane+j*32;ix[j]=base+c;v[j]=ix[j]<sizes[l]?scores[((long long)gr*M+rr)*N+ix[j]]:-INFINITY;}
 if(w==0)for(int k=0;k<10;k++){float best=-INFINITY;int bi=2147483647;for(int j=0;j<4;j++)if(v[j]>best||(v[j]==best&&ix[j]<bi)){best=v[j];bi=ix[j];}for(int s=16;s;s/=2){float b=__shfl_down_sync(0xffffffff,best,s);int z=__shfl_down_sync(0xffffffff,bi,s);if(b>best||(b==best&&z<bi)){best=b;bi=z;}}best=__shfl_sync(0xffffffff,best,0);bi=__shfl_sync(0xffffffff,bi,0);if(lane==0){vals[dest+k]=best;out[dest+k]=bi<sizes[l]?ids[off[l]+bi]:-1;}for(int j=0;j<4;j++)if(ix[j]==bi)v[j]=-INFINITY;}
}
// True SIMT matrix tile: each loaded X value serves BM query rows. FP32 FMA only.
template<int BM> __device__ void fused_impl(const float* X,const float* Q,const int* counts,const int* pairs,const long long* sizes,const long long* off,const long long* xid,const long long* tasks,const long long* pd,float* vals,long long* out,int B){
 int task=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(tasks[mid]<=task)lo=mid;else hi=mid;}int l=lo,nt=(sizes[l]+127)/128,local=task-tasks[l],qb=(local/nt)*BM,nb=(local%nt)*128;
 __shared__ float qs[BM][16],xs[16][128],ss[BM][128];int t=threadIdx.x,col=t%128,par=t/128;float acc[BM/2];for(int r=0;r<BM/2;r++)acc[r]=0;
 for(int k=0;k<200;k+=16){for(int i=t;i<BM*16;i+=256){int r=i/16,d=k+i%16,qr=qb+r;qs[r][i%16]=(qr<counts[l]&&d<200)?Q[(long long)(pairs[l*B+qr]/256)*200+d]:0;}for(int i=t;i<128*16;i+=256){int c=i/16,d=k+i%16;xs[i%16][c]=(nb+c<sizes[l]&&d<200)?X[(off[l]+nb+c)*200+d]:0;}__syncthreads();
 #pragma unroll
 for(int kk=0;kk<16;kk++){
 float x=xs[kk][col];
 #pragma unroll
 for(int r=0;r<BM/2;r++)acc[r]=fmaf(qs[par+r*2][kk],x,acc[r]);}
 __syncthreads();}
 for(int r=0;r<BM/2;r++)ss[par+r*2][col]=(nb+col<sizes[l])?acc[r]:-INFINITY;__syncthreads();int lane=t%32,w=t/32;
 for(int r=w;r<BM;r+=8){if(qb+r>=counts[l])continue;int pair=pairs[l*B+qb+r];long long dest=(pd[pair]+nb/128)*10;float v[4];int ix[4];for(int j=0;j<4;j++){ix[j]=lane+j*32;v[j]=ss[r][ix[j]];}
 for(int k=0;k<10;k++){float best=-INFINITY;int bi=2147483647;for(int j=0;j<4;j++)if(v[j]>best||(v[j]==best&&ix[j]<bi)){best=v[j];bi=ix[j];}for(int s=16;s;s/=2){float b=__shfl_down_sync(0xffffffff,best,s);int z=__shfl_down_sync(0xffffffff,bi,s);if(b>best||(b==best&&z<bi)){best=b;bi=z;}}best=__shfl_sync(0xffffffff,best,0);bi=__shfl_sync(0xffffffff,bi,0);if(lane==0){vals[dest+k]=best;out[dest+k]=nb+bi<sizes[l]?xid[off[l]+nb+bi]:-1;}for(int j=0;j<4;j++)if(ix[j]==bi)v[j]=-INFINITY;}
 }
}
#define FUSED(M) extern "C" __global__ void fused##M(const float* X,const float* Q,const int* c,const int* p,const long long* s,const long long* o,const long long* ids,const long long* tasks,const long long* pd,float* v,long long* out,int B){fused_impl<M>(X,Q,c,p,s,o,ids,tasks,pd,v,out,B);}
FUSED(8) FUSED(16) FUSED(32)
// Query-local hierarchical merge: each warp reduces a chunk; repeated passes compact top10.
extern "C" __global__ void merge(const float* v,const long long* ids,const long long* qoff,float* ov,long long* oi,int chunks,int stride){int q=blockIdx.x,ch=blockIdx.y,t=threadIdx.x;long long begin=qoff[q]+(long long)ch*stride,end=min(qoff[q+1],begin+stride);__shared__ float sv[256];__shared__ long long si[256],chosen[10];for(int k=0;k<10;k++){float best=-INFINITY;long long bi=0x7fffffffffffffffLL;for(long long i=begin+t;i<end;i+=256){long long id=ids[i];bool ok=id>=0;for(int j=0;j<k;j++)if(id==chosen[j])ok=false;if(ok&&(v[i]>best||(v[i]==best&&id<bi))){best=v[i];bi=id;}}sv[t]=best;si[t]=bi;__syncthreads();for(int s=128;s;s/=2){if(t<s&&(sv[t+s]>sv[t]||(sv[t+s]==sv[t]&&si[t+s]<si[t]))){sv[t]=sv[t+s];si[t]=si[t+s];}__syncthreads();}if(t==0){chosen[k]=si[0];ov[((long long)q*chunks+ch)*10+k]=sv[0];oi[((long long)q*chunks+ch)*10+k]=si[0]==0x7fffffffffffffffLL?-1:si[0];}__syncthreads();}}
