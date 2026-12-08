#pragma once
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <stdint.h>
#include <faiss/gpu/utils/Select.cuh>
using U=unsigned; using K=unsigned long long;
constexpr int SEARCH_BEAM=256;
constexpr int N=10000000,D=200,NP=(N+2)/3,MAXP=32768,CACHEP=131072,MAXV=524288;
struct State {int beam,width,extra,rule,qi,epoch,round,npage,ndemand,nvote,nchosen,ncache,done,error,skip_round,pref_expanded,pref_referenced,nonblocking; U skip_page;};
struct Dev {int terminal_guard; cudaGraphConditionalHandle gate; State*s; const U*order,*inv; const float*queries; unsigned char*backing,*cache; U*seen,*expanded,*slot,*pages,*chosen,*dir,*prefetch_tag,*prefetch_ref,*anchor_weight,*prefetch_round; unsigned short*counts; float*centers; K*votes,*vkeys,*pkeys,*front,*keys; U*vtouch;};
__device__ K key(float v,U id){U b=__float_as_uint(v); b=(b&0x80000000u)?~b:(b^0x80000000u);return (K(b)<<32)|U(~id);}
__device__ U ident(K k){return ~U(k);}
__device__ float value(K k){U b=k>>32;b=(b&0x80000000u)?(b^0x80000000u):~b;return __uint_as_float(b);}
__global__ void empty_kernel(){}
__global__ void pack_pages(const float*x,const U*g,const U*order,unsigned char*out,float*centers){
 int p=blockIdx.x,t=threadIdx.x;
 for(int k=t;k<1024;k+=256){int r=k/264,off=k%264;U z=0;if(r<3&&p*3+r<N){U id=order[p*3+r];z=off<200?__float_as_uint(x[(size_t)id*200+off]):g[(size_t)id*64+off-200];}((U*)(out+(size_t)p*4096))[k]=z;}
 if(t<200){float v=0;int nr=min(3,N-p*3);for(int j=0;j<nr;j++)v+=x[(size_t)order[p*3+j]*200+t];centers[(size_t)p*200+t]=v/nr;}
}
__global__ void build_dir(const U*g,const U*order,const U*inv,U*out,unsigned short*cnt){
 using R=cub::BlockRadixSort<U,256,1>;using R64=cub::BlockRadixSort<K,256,1>;
 __shared__ union {typename R::TempStorage a;typename R64::TempStorage b;} temp;
 __shared__ U a[256];int p=blockIdx.x,t=threadIdx.x;U v=0xffffffff;
 if(t<192&&p*3+t/64<N){v=inv[g[(size_t)order[p*3+t/64]*64+t%64]]/3;if(v==p)v=0xffffffff;}
 U reg[1]={v};R(temp.a).Sort(reg);a[t]=reg[0];__syncthreads();
 K kval=0;if(a[t]!=0xffffffff&&(t==0||a[t]!=a[t-1])){int j=t+1;while(j<256&&a[j]==a[t])j++;kval=(K(j-t)<<32)|U(~a[t]);}
 __syncthreads();K ks[1]={kval};R64(temp.b).SortDescending(ks);
 if(t<32){out[(size_t)p*32+t]=ks[0]?ident(ks[0]):0xffffffff;cnt[(size_t)p*32+t]=ks[0]>>32;}
}
// Official Faiss bounded block queues: scan input, retain at most K per warp,
// merge bounded queues; no whole-input sorting. Encoded key gives exact ID ties.
template<int CAP> __device__ void bounded_select(const K*in,int n,K*out,int want,K*sk,U*sv){
 faiss::gpu::BlockSelect<K,U,true,faiss::gpu::Comparator<K>,CAP,4,128> q(0,0,sk,sv,want);
 int i=threadIdx.x,lim=n/128*128;for(;i<lim;i+=128)q.add(in[i],0);
 if(i<n)q.addThreadQ(in[i],0);q.reduce();__syncthreads();
 for(int j=threadIdx.x;j<want;j+=128)out[j]=sk[j];__syncthreads();
}
__device__ void select_top(const K*in,int n,K*out,int want){
 __shared__ K sk[4*512];__shared__ U sv[4*512];
 if(want<=32)bounded_select<32>(in,n,out,want,sk,sv);
 else if(want<=64)bounded_select<64>(in,n,out,want,sk,sv);
 else if(want<=128)bounded_select<128>(in,n,out,want,sk,sv);
 else if(want<=256)bounded_select<256>(in,n,out,want,sk,sv);
 else bounded_select<512>(in,n,out,want,sk,sv);
}
__global__ void init_query(Dev a,State s){
 if(threadIdx.x==0){*a.s=s;a.s->npage=0;a.s->ncache=0;a.s->round=0;a.s->done=0;a.s->error=0;for(int j=0;j<4;j++){U p=a.inv[j*(N/4)]/3;if(a.seen[p]!=s.epoch){a.seen[p]=s.epoch;a.pages[a.s->npage++]=p;}}a.s->ndemand=a.s->npage;}
 for(int i=threadIdx.x;i<512;i+=256)a.front[i]=0;
}
__global__ void prepare(Dev a){
 using Scan=cub::BlockScan<int,256>;__shared__ typename Scan::TempStorage temp;
 int eligible[2],rank[2],total;K saved[2];int t=threadIdx.x;
 #pragma unroll
 for(int j=0;j<2;j++){int i=t*2+j;saved[j]=i<a.s->beam?a.front[i]:0;eligible[j]=saved[j]&&a.expanded[ident(saved[j])]!=(U)a.s->epoch;}
 Scan(temp).ExclusiveSum(eligible,rank,total);
 #pragma unroll
 for(int j=0;j<2;j++)if(eligible[j]&&rank[j]<a.s->width){U id=ident(saved[j]);a.chosen[rank[j]]=id;a.expanded[id]=a.s->epoch;if(a.prefetch_tag[a.inv[id]/3]==(U)a.s->epoch)atomicAdd(&a.s->pref_expanded,1);}
 if(t==0){a.s->round++;a.s->nchosen=min(total,a.s->width);a.s->npage=0;a.s->nvote=0;a.s->done=total==0;if(a.gate)cudaGraphSetConditional(a.gate,total>0);}
}
__global__ void demand(Dev a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.s->nchosen*64)return;
 U id=a.chosen[i/64],p=a.inv[id]/3,r=a.inv[id]%3;
 if(a.seen[p]!=(U)a.s->epoch||a.slot[p]>=(U)a.s->ncache){atomicExch(&a.s->error,1);return;}
 U v=((U*)(a.cache+(size_t)a.slot[p]*4096+r*1056+800))[i%64];U dest=a.inv[v]/3;if(a.prefetch_tag[dest]==(U)a.s->epoch&&atomicExch(a.prefetch_ref+dest,U(a.s->epoch))!=(U)a.s->epoch)atomicAdd(&a.s->pref_referenced,1);
 if(atomicExch(a.seen+dest,U(a.s->epoch))!=(U)a.s->epoch){if(a.s->extra>=8)a.anchor_weight[dest]=(U(a.s->epoch)<<12)|U(a.s->round);int j=atomicAdd(&a.s->npage,1);if(j<MAXP)a.pages[j]=dest;else atomicExch(&a.s->error,2);}
}
__global__ void vote(Dev a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.s->npage*32)return;U p=a.pages[i/32],r=a.dir[(size_t)p*32+i%32];
 U w=a.counts[(size_t)p*32+i%32];if(a.s->rule!=1){U total=w;for(int off=16;off;off/=2)total+=__shfl_xor_sync(0xffffffff,total,off);w=max(1u,100000u*w/max(total,1u));}
 if(r==0xffffffff||a.seen[r]==(U)a.s->epoch)return;
 U ver=(U(a.s->epoch)<<12)|U(a.s->round);K old=a.votes[r],assumed;
 do{assumed=old;K next=(K(ver)<<32)|U((U(assumed>>32)==ver?U(assumed):0)+w);old=atomicCAS(a.votes+r,assumed,next);}while(old!=assumed);
 if(U(assumed>>32)!=ver){int j=atomicAdd(&a.s->nvote,1);if(j<MAXV)a.vtouch[j]=r;else atomicExch(&a.s->error,3);}
}
__global__ void vote_keys(Dev a){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<a.s->nvote){U p=a.vtouch[i];a.vkeys[i]=(K(U(a.votes[p]))<<32)|U(~p);}}
__global__ void select_pages(Dev a){select_top(a.vkeys,a.s->nvote,a.pkeys,a.s->rule==3?256:a.s->extra);}
__global__ void centroid_keys(Dev a){if(a.terminal_guard&&a.s->done)return;
 int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;if(i>=256)return;K pk=a.pkeys[i];float v=0;
 if(pk){U p=ident(pk);for(int d=l;d<200;d+=32)v+=a.centers[(size_t)p*200+d]*a.queries[(size_t)a.s->qi*200+d];}
 for(int o=16;o;o/=2)v+=__shfl_down_sync(0xffffffff,v,o);if(!l)a.vkeys[i]=pk?key(v,ident(pk)):0;
}
__global__ void select_centroid(Dev a){if(a.terminal_guard&&a.s->done)return;select_top(a.vkeys,256,a.pkeys,a.s->extra);}
__global__ void append_pages(Dev a){if(a.terminal_guard&&a.s->done)return;
 if(!threadIdx.x)a.s->ndemand=a.s->npage;__syncthreads();int i=threadIdx.x;
 if(i<a.s->extra){K k=a.pkeys[i];if(k){U p=ident(k);if(a.s->round==a.s->skip_round&&(a.s->skip_page==0xffffffffu||a.s->skip_page==p))return;if(atomicExch(a.seen+p,U(a.s->epoch))!=(U)a.s->epoch)a.pages[atomicAdd(&a.s->npage,1)]=p;}}
}
__global__ void set_demand(Dev a){if(!threadIdx.x)a.s->ndemand=a.s->npage;}
__global__ void gather(Dev a,int offset,int length){
 int j=blockIdx.x;if(j>=length||offset+j>=a.s->npage)return;int at=offset+j;U p=a.pages[at];int slot=a.s->ncache+at;
 if(slot>=CACHEP){if(!threadIdx.x)atomicExch(&a.s->error,4);return;}
 if(!threadIdx.x)a.slot[p]=slot;for(int k=threadIdx.x;k<1024;k+=256)((U*)(a.cache+(size_t)slot*4096))[k]=((U*)(a.backing+(size_t)p*4096))[k];
}
__global__ void score_pages(Dev a,int offset,int length){
 int t=blockIdx.x*blockDim.x+threadIdx.x,v=t/32,l=t%32;
 if(t<a.s->beam)a.keys[t]=a.front[t];
 int n=max(0,min(length,a.s->npage-offset))*3;if(v>=n)return;
 U p=a.pages[offset+v/3];int r=v%3;K result=0;
 if(p*3+r<N){U id=a.order[p*3+r];const float*x=(const float*)(a.cache+(size_t)(a.s->ncache+offset+v/3)*4096+r*1056);float val=0;
  for(int d=l;d<200;d+=32)val+=x[d]*a.queries[(size_t)a.s->qi*200+d];for(int o=16;o;o/=2)val+=__shfl_down_sync(0xffffffff,val,o);result=key(val,id);}
 if(!l)a.keys[a.s->beam+v]=result;
}
__global__ void merge_front(Dev a,int offset,int length){select_top(a.keys,a.s->beam+3*max(0,min(length,a.s->npage-offset)),a.front,a.s->beam);}
__global__ void advance(Dev a){if(!threadIdx.x)a.s->ncache+=a.s->npage;}
__global__ void micro_score(const float*x,const float*q,K*out,int n){int v=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;if(v>=n)return;float s=0;for(int d=l;d<200;d+=32)s+=x[(size_t)v*200+d]*q[d];for(int o=16;o;o/=2)s+=__shfl_down_sync(0xffffffff,s,o);if(!l)out[v]=key(s,v);}
__global__ void micro_select(const K*in,int n,K*out,int k){select_top(in,n,out,k);}

// Diagnostic only: standalone exact scores for the extra suffix, no frontier writes.
__global__ void extra_scores(Dev a,int offset,int length,K*out){
 int v=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
 if(v>=length*3)return;U p=a.pages[offset+v/3];int r=v%3;float val=0;
 if(p*3+r<N){const float*x=(const float*)(a.cache+(size_t)(a.s->ncache+offset+v/3)*4096+r*1056);for(int d=l;d<200;d+=32)val+=x[d]*a.queries[(size_t)a.s->qi*200+d];}
 for(int o=16;o;o/=2)val+=__shfl_down_sync(0xffffffff,val,o);
 if(!l)out[v]=p*3+r<N?key(val,a.order[p*3+r]):0;
}
__global__ void shard_pages(Dev a,K*out){if(a.terminal_guard&&a.s->done)return;
 int k=a.s->rule==3?256:a.s->extra;
 int lo=(long long)a.s->nvote*blockIdx.x/gridDim.x,hi=(long long)a.s->nvote*(blockIdx.x+1)/gridDim.x;
 select_top(a.vkeys+lo,hi-lo,out+blockIdx.x*k,k);
}

__global__ void merge_shards(Dev a,const K*in){if(a.terminal_guard&&a.s->done)return;int k=a.s->rule==3?256:a.s->extra;select_top(in,8*k,a.pkeys,k);}
