from kernels import SRC
LIST_SRC=SRC+r'''
extern "C" __global__ void scan_tiles(const float* X,const long long* xid,const float* q,const long long* tasks,float* scores,long long* ids){
 typedef cub::BlockRadixSort<unsigned long long,256,4> Sort;
 __shared__ typename Sort::TempStorage temp;__shared__ float ds[1024],qs[200];
 int t=threadIdx.x,l=t%32,w=t/32;const long long* task=tasks+blockIdx.x*4;
 int qr=task[0],n=task[2];long long start=task[1],dest=task[3];if(t<200)qs[t]=q[qr*200+t];__syncthreads();
 for(int i=w;i<1024;i+=8){float s=0;if(i<n){for(int j=l;j<200;j+=32)s=fmaf(X[(start+i)*200+j],qs[j],s);for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);}if(l==0)ds[i]=(i<n)?s:-1.0f/0.0f;}
 __syncthreads();unsigned long long v[4];for(int j=0;j<4;j++)v[j]=key(-ds[t*4+j],t*4+j);Sort(temp).Sort(v);
 for(int j=0;j<4;j++)if(t*4+j<10){int i=(unsigned)v[j];scores[dest+t*4+j]=ds[i];ids[dest+t*4+j]=(i<n)?xid[start+i]:-1;}
}
extern "C" __global__ void select_tiles(const float* S,const long long* xid,int n,const long long* dest,float* scores,long long* ids){
 typedef cub::BlockRadixSort<unsigned long long,256,4> Sort;
 __shared__ typename Sort::TempStorage temp;int t=threadIdx.x,r=blockIdx.x,base=blockIdx.y*1024;unsigned long long v[4];
 for(int j=0;j<4;j++){int i=base+t*4+j;v[j]=key(i<n?-S[(size_t)r*n+i]:1.0f/0.0f,i);}
 Sort(temp).Sort(v);
 for(int j=0;j<4;j++)if(t*4+j<10){int i=(unsigned)v[j];long long o=dest[r]+blockIdx.y*10+t*4+j;scores[o]=i<n?S[(size_t)r*n+i]:-1.0f/0.0f;ids[o]=i<n?xid[i]:-1;}
}
extern "C" __global__ void merge10(const float* S,const long long* ids,const long long* offsets,long long* out){
 __shared__ float vals[256];__shared__ long long ix[256],chosen[10];int t=threadIdx.x,r=blockIdx.x;
 for(int k=0;k<10;k++){
  float best=-1.0f/0.0f;long long bid=0x7fffffffffffffffLL;
  for(long long i=offsets[r]+t;i<offsets[r+1];i+=256){long long id=ids[i];bool ok=id>=0;for(int j=0;j<k;j++)if(id==chosen[j])ok=false;float v=S[i];if(ok && (v>best || (v==best && id<bid))){best=v;bid=id;}}
  vals[t]=best;ix[t]=bid;__syncthreads();
  for(int s=128;s;s/=2){if(t<s && (vals[t+s]>vals[t] || (vals[t+s]==vals[t] && ix[t+s]<ix[t]))){vals[t]=vals[t+s];ix[t]=ix[t+s];}__syncthreads();}
  if(t==0){chosen[k]=ix[0];out[r*10+k]=ix[0];}__syncthreads();
 }
}
'''
