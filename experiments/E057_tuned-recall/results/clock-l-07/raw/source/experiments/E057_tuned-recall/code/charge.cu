// L0 CAGRA stage microbenchmarks, using resident synthetic inputs of the same
// dimensions. These never provide answers to the search. Device time only.
#include <cuda_fp16.h>
typedef unsigned U;
__device__ __forceinline__ U mix(U x){return x*2654435761u;}
__device__ bool insert(U *p,U key,U mask){
  U k=mix(key)&mask;
  for(U i=0;i<=mask;++i,k=(k+1)&mask){
    U was=atomicCAS(p+k,0xffffffffu,key);
    if(was==0xffffffffu) return true;
    if(was==key) return false;
  }
  return false;
}
// Each block plans new neighbors, visited set per query, page sets private per query.
extern "C" __global__ void plan(const U* nodes,U *seen,U *directory,U *dst,U *count,U nonce,int degree,int shift){
  int q=blockIdx.x, t=threadIdx.x;
  if(t>=degree)return;
  U id=(nodes[128*q+t]+nonce)%30000000u;
  if(shift==2 && !insert(seen+q*32768,id,32767))return;
  U page=(id>>shift)+(shift==4?7500000u:0u);
  if(insert(directory+q*32768,page,32767))dst[atomicAdd(count,1u)&2097151]=page;
}
// Score a padded wave of up to 128 candidates / query and merge with
// the 256-element pool. One block per query. Only top-2 unexpanded
// parents must be selected before the next adjacency fetch.
extern "C" __global__ void score(const half *x,const float* q,const U* ids,const float* old,
                                 float *out,U *parents,int m,int head){
  int b=blockIdx.x,t=threadIdx.x;
  __shared__ float d[512];
  __shared__ U key[512];
  d[t]=old[b*256+t];key[t]=t;
  d[t+256]=1e30f;key[t+256]=0xffffffffu;
  int lane=t&7;
  __syncthreads();
  for(int i=t/8;i<m;i+=32){
    int v=128*b+i;float acc=0;
    for(int k=lane;k<512;k+=8){
      float a=__half2float(x[((v+head)&65535)*512+k])-q[b*512+k];acc+=a*a;
    }
    for(int j=4;j;j>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,j,8);
    if(!lane){d[i+256]=acc;key[i+256]=ids[v];}
  }
  __syncthreads();
  for(int width=2;width<=512;width*=2)for(int stride=width/2;stride;stride/=2){
    int a=2*t-(t&(stride-1)),k=a+stride;
    bool desc=(a&width);
    if((d[a]>d[k]||(d[a]==d[k]&&key[a]>key[k]))!=desc){
      float h=d[a];d[a]=d[k];d[k]=h;
      U f=key[a];key[a]=key[k];key[k]=f;
    }
    __syncthreads();
  }
  out[b*256+t]=d[t];
  // In the synthetic pool the 16 leading old IDs have been expanded.
  if(t==0){
    int n=0;
    for(int i=0;i<256&&n<2;i++)if(key[i]>=16)parents[b*2+n++]=key[i];
  }
}

extern "C" __global__ void finish(const unsigned* original, const unsigned* ids, const float* d, unsigned* out, float* result, int off,int nb) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<10*nb){int src=(i/10)*256+i%10;
    out[i]=original[ids[src+off]];result[i]=d[src];
  }
}
