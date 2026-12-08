#include <cuda_fp16.h>
#include <mma.h>
#include <cuda/atomic>
#include <cub/block/block_radix_sort.cuh>
#include "score.cuh"
using namespace nvcuda;
using U=unsigned; using Q=unsigned long long;
constexpr U BAD=0xffffffffu; constexpr Q INF=~Q(0);
enum {EPOCH,FINISH,CURSOR,DONE,NTASK,NNAV,LOADED,NSCORE,ROUND,ERROR,NBEST,NPARENTS};
constexpr int STRIDE=5504,MAXROUND=128;
__device__ Q tick(){Q t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__device__ U acquire(U*p){return cuda::atomic_ref<U,cuda::thread_scope_device>(*p).load(cuda::memory_order_acquire);}
__device__ void release(U*p,U v){cuda::atomic_ref<U,cuda::thread_scope_device>(*p).store(v,cuda::memory_order_release);}
__device__ Q key(float x,U id){U u=__float_as_uint(x);U z=(u&0x80000000u)?~u:(u^0x80000000u);return(Q(~z)<<32)|id;}

// Each 64-thread page team owns one page credit. Named barriers 1..4
// synchronize only that team; barrier 0 remains reserved for CTA joins.
__device__ __forceinline__ void page_sync(int group){asm volatile("bar.sync %0, 64;"::"r"(group+1):"memory");}
__device__ __forceinline__ void page_work(const U*source,const int*source_map,const half*q,U*cache,int*slots,U*flags,float*scores,U*tasks,U*nav,U*s,Q*pt,U*pi,int N,int mode,int tensor,int epoch,int task,int local,int group,int*cs,int*enabled,float*values){
 int lane=local&31,warp=local>>5;
 if(!local){int p=tasks[task];cs[1]=p;cs[0]=slots[p];cs[2]=cs[0]<0;
  if(cs[2]){int slot=atomicAdd(s+LOADED,1u);if(slot>=16384||source_map[p]<0){atomicCAS(s+ERROR,0u,13u);slot=0;}cs[0]=slot;slots[p]=slot;pi[slot]=p;pt[slot*5]=tick();pt[slot*5+4]=epoch-1;}}
 page_sync(group);int slot=cs[0],p=cs[1];
 if(cs[2]){
  for(int i=local;i<1024;i+=64)cache[(size_t)slot*1024+i]=source[(size_t)source_map[p]*1024+i];
  page_sync(group);if(!local)pt[slot*5+1]=tick();
  for(int row=0;row<3;row++){
   float tmp[4];
   #pragma unroll
   for(int k=0;k<4;k++){int j=local+k*64;tmp[k]=j<200?__uint_as_float(cache[(size_t)slot*1024+row*264+j]):0;}
   page_sync(group);
   #pragma unroll
   for(int k=0;k<4;k++){int j=local+k*64;if(j<200)((half*)(cache+(size_t)slot*1024))[row*528+j]=__float2half(tmp[k]);}
   page_sync(group);
  }
  page_sync(group);if(!local)pt[slot*5+2]=tick();
 }
 if(local<16){U id=local<3?cache[(size_t)slot*1024+1016+local]:BAD;enabled[local]=id<(U)N&&!(flags[id]&2)&&((mode!=0&&cs[2])||(flags[id]&1));}
 page_sync(group);
 if(tensor&1){if(warp==0 && (enabled[0]||enabled[1]||enabled[2]))mma_rows<1,false>(cache,cs,enabled,q,values,nullptr,local);}
 else for(int row=warp;row<3;row+=2)if(enabled[row]){
  const half*x=(const half*)(cache+(size_t)slot*1024)+row*528;float s0=0,s1=0;
  for(int j=lane*2;j<200;j+=64){float2 a=__half22float2(*(const half2*)(x+j)),b=__half22float2(*(const half2*)(q+j));s0=fmaf(a.x,b.x,s0);s1=fmaf(a.y,b.y,s1);}
  float sum=s0+s1;for(int delta=16;delta;delta>>=1)sum+=__shfl_down_sync(0xffffffff,sum,delta);if(!lane)values[row]=sum;
 }
 page_sync(group);
 if(local<3){U id=cache[(size_t)slot*1024+1016+local];if(enabled[local]){scores[id]=values[local];atomicOr(flags+id,2u);atomicAdd(s+NSCORE,1u);}
  if(id<(U)N&&mode>=2&&cs[2]&&!(atomicOr(flags+id,1u)&1u)){int at=atomicAdd(s+NNAV,1u);nav[at]=id;}}
 page_sync(group);if(!local&&cs[2])pt[slot*5+3]=tick();page_sync(group);
}
// One controller CTA + eight worker CTAs. Four page credits per worker = 32 total.
// Backend is resident raw 4 KiB pages; only published requests can populate active cache.
extern "C" __global__ void resident(const U*source,const int*source_map,const U*inv,const float*query,U*cache,int*slots,U*flags,float*scores,U*page_epoch,U*tasks,U*nav,Q*best,U*s,Q*stamps,U*trace,Q*page_times,U*page_ids,int N,int mode,int L,int tensor,int detail){
 int tid=threadIdx.x,lane=tid%32,warp=tid/32; constexpr int WORKERS=8,TILE=4;
 if(blockIdx.x==0){
  typedef cub::BlockRadixSort<Q,256,16> Sort; __shared__ typename Sort::TempStorage sort_storage;
  __shared__ U parents[16];__shared__ int np;
  if(tid<L)best[tid]=INF;
  __syncthreads();if(!tid){stamps[0]=tick();s[NBEST]=0;}
  for(int round=0;round<MAXROUND;round++){
   if(!tid){np=0;s[NNAV]=s[NTASK]=s[CURSOR]=s[DONE]=0;s[ROUND]=round;
    if(round)for(int j=0;j<(int)s[NBEST]&&np<16;j++){U v=U(best[j]);if(!(flags[v]&4)){flags[v]|=4;parents[np++]=v;}}
    s[NPARENTS]=np;stamps[8+round*8]=tick();
   }__syncthreads();
   if(round&&!np)break;
   // Discover required nodes, deduplicate pages, and publish work only after all descriptors are ready.
   int count=round?np*64:4;
   for(int j=tid;j<count;j+=256){U v;
    if(!round)v=U(j)*(N/4);
    else{U par=parents[j/64],pos=inv[par],p=pos/3;int slot=slots[p];if(slot<0){atomicCAS(s+ERROR,0u,10u);continue;}v=cache[(size_t)slot*1024+(pos%3)*264+200+j%64];}
    if(v>=(U)N)continue;
    if(!(atomicOr(flags+v,1u)&1u)){int at=atomicAdd(s+NNAV,1u);nav[at]=v;U p=inv[v]/3;
     if(atomicExch(page_epoch+p,U(round+1))!=U(round+1)){int k=atomicAdd(s+NTASK,1u);tasks[k]=p;}
    }
   }__syncthreads();
   if(!tid){stamps[8+round*8+1]=tick();release(s+EPOCH,round+1);Q deadline=tick()+2000000000ull;
    while(acquire(s+DONE)!=WORKERS){if(tick()>deadline){atomicCAS(s+ERROR,0u,11u);break;}__nanosleep(64);}
    stamps[8+round*8+2]=tick();
   }__syncthreads();if(s[ERROR])break;
   int old=s[NBEST],nn=s[NNAV];Q items[16];
   for(int k=0;k<16;k++){int i=tid*16+k;items[k]=i<old?best[i]:(i<old+nn?key(scores[nav[i-old]],nav[i-old]):INF);}
   Sort(sort_storage).SortBlockedToStriped(items);__syncthreads();
   for(int k=0;k<16;k++){int i=k*256+tid;if(i<L)best[i]=items[k];}
   __syncthreads();if(!tid){s[NBEST]=min(L,old+nn);stamps[8+round*8+3]=tick();stamps[8+round*8+4]=s[NTASK];stamps[8+round*8+5]=nn;stamps[8+round*8+6]=np;stamps[8+round*8+7]=s[LOADED];}
   if(detail){U*t=trace+round*STRIDE;if(tid==0){t[0]=np;t[1]=nn;t[2]=s[NTASK];t[3]=s[NBEST];}if(tid<np)t[16+tid]=parents[tid];for(int i=tid;i<nn;i+=256)t[32+i]=nav[i];for(int i=tid;i<(int)s[NTASK];i+=256)t[4128+i]=tasks[i];if(tid<(int)s[NBEST])t[5152+tid]=U(best[tid]);}
   __syncthreads();
   if(round==MAXROUND-1&&tid==0)atomicCAS(s+ERROR,0u,12u);
  }
  // Common endpoint precision: only cached final candidates, same cost for all paths.
  if(!tid)stamps[2]=tick();
  __shared__ half qfinal[208];
  if(tid<208)qfinal[tid]=tid<200?__float2half(query[tid]):__float2half(0);
  __syncthreads();
  for(int r=warp;r<(int)s[NBEST];r+=8){
   U id=U(best[r]),pos=inv[id];int slot=slots[pos/3];
   const half*x=(const half*)(cache+(size_t)slot*1024)+(pos%3)*528;
   float s0=0,s1=0;
   for(int j=lane*2;j<200;j+=64){
    float2 a=__half22float2(*(const half2*)(x+j)),b=__half22float2(*(const half2*)(qfinal+j));
    s0=fmaf(a.x,b.x,s0);s1=fmaf(a.y,b.y,s1);
   }
   float sum=s0+s1;
   for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffff,sum,d);
   if(!lane)best[r]=key(sum,id);
  }
  __syncthreads();
  typedef cub::BlockRadixSort<Q,256,1> FinalSort;
  __shared__ typename FinalSort::TempStorage final_storage;
  Q last[1]={tid<(int)s[NBEST]?best[tid]:INF};
  FinalSort(final_storage).Sort(last);__syncthreads();
  if(tid<(int)s[NBEST])best[tid]=last[0];
  __syncthreads();
  if(!tid){stamps[3]=tick();stamps[1]=tick();release(s+FINISH,1);}
 }else if(tensor>=6){
  __shared__ half qpage[208];__shared__ int pcs[4][4],pen[4][16],ptask[4],pep,pstart;__shared__ float pv[4][16];
  int group=tid/64,local=tid%64;
  if(tid<208)qpage[tid]=tid<200?__float2half(query[tid]):__float2half(0);__syncthreads();int prev=0;
  while(true){
   if(!tid){while((pep=acquire(s+EPOCH))==prev&&!acquire(s+FINISH))__nanosleep(64);if(acquire(s+FINISH))pep=-1;}
   __syncthreads();if(pep<0)break;prev=pep;
   if(tensor<8){
    while(true){if(!tid)pstart=atomicAdd(s+CURSOR,4u);__syncthreads();if(pstart>=(int)s[NTASK])break;
     if(pstart+group<(int)s[NTASK])page_work(source,source_map,qpage,cache,slots,flags,scores,tasks,nav,s,page_times,page_ids,N,mode,tensor,pep,pstart+group,local,group,pcs[group],pen[group],pv[group]);
     __syncthreads();}
   }else{
    while(true){if(!local)ptask[group]=atomicAdd(s+CURSOR,1u);page_sync(group);int task=ptask[group];if(task>=(int)s[NTASK])break;
     page_work(source,source_map,qpage,cache,slots,flags,scores,tasks,nav,s,page_times,page_ids,N,mode,tensor,pep,task,local,group,pcs[group],pen[group],pv[group]);}
   }
   __syncthreads();if(!tid)cuda::atomic_ref<U,cuda::thread_scope_device>(s[DONE]).fetch_add(1,cuda::memory_order_release);__syncthreads();
  }
 }else{
  __shared__ __align__(32) half qhalf[208];
  __shared__ U ids[16],pids[TILE];__shared__ int cs[TILE],fresh[TILE],start,npage,epoch,any_score;__shared__ float values[16],partial[48];__shared__ int enabled[16];
  if(tid<208)qhalf[tid]=tid<200?__float2half(query[tid]):__float2half(0);
  __syncthreads();int prev=0;
  while(true){
   if(!tid){while((epoch=acquire(s+EPOCH))==prev&&!acquire(s+FINISH))__nanosleep(64);if(acquire(s+FINISH))epoch=-1;}
   __syncthreads();if(epoch<0)break;prev=epoch;
   while(true){
    if(!tid){start=atomicAdd(s+CURSOR,TILE);npage=min(TILE,max(0,int(s[NTASK])-start));}
    __syncthreads();if(!npage)break;
    if(tid<npage){U p=tasks[start+tid];pids[tid]=p;int slot=slots[p];fresh[tid]=(slot<0);if(slot<0){slot=atomicAdd(s+LOADED,1u);if(slot>=16384||source_map[p]<0){atomicCAS(s+ERROR,0u,13u);slot=0;}slots[p]=slot;page_ids[slot]=p;page_times[slot*5]=tick();page_times[slot*5+4]=epoch-1;}cs[tid]=slot;}
    __syncthreads();
    if(!s[ERROR]){
     for(int i=tid;i<npage*1024;i+=256){int p=i/1024;if(fresh[p])cache[(size_t)cs[p]*1024+i%1024]=source[(size_t)source_map[pids[p]]*1024+i%1024];}
     __syncthreads();if(tid<npage&&fresh[tid])page_times[cs[tid]*5+1]=tick();
     // All raw float loads precede the overlapping in-place half stores.
     for(int p=0;p<npage;p++)if(fresh[p]){float tmp[3];for(int k=0;k<3;k++){int j=tid+k*256;tmp[k]=j<600?__uint_as_float(cache[(size_t)cs[p]*1024+(j/200)*264+j%200]):0;}__syncthreads();for(int k=0;k<3;k++){int j=tid+k*256;if(j<600)((half*)(cache+(size_t)cs[p]*1024))[(j/200)*528+j%200]=__float2half(tmp[k]);}__syncthreads();}
     if(tid<npage&&fresh[tid])page_times[cs[tid]*5+2]=tick();
     if(tid<16){int p=tid/3;U id=p<npage?cache[(size_t)cs[p]*1024+1016+tid%3]:BAD;ids[tid]=id;enabled[tid]=id<(U)N&&!(flags[id]&2)&&((mode!=0&&fresh[p])||(flags[id]&1));}
     __syncthreads();
     if(!tid){any_score=0;for(int j=0;j<16;j++)any_score+=enabled[j];}__syncthreads();
     if(any_score)score_rows(cache,cs,enabled,qhalf,values,partial,tensor,tid);
     __syncthreads();if(tid<16&&enabled[tid]){U v=ids[tid];scores[v]=values[tid];atomicOr(flags+v,2u);atomicAdd(s+NSCORE,1u);}
     __syncthreads();if(tid<npage*3&&ids[tid]<(U)N&&mode>=2&&fresh[tid/3]){U v=ids[tid];if(!(atomicOr(flags+v,1u)&1u)){int at=atomicAdd(s+NNAV,1u);nav[at]=v;}}
     __syncthreads();if(tid<npage&&fresh[tid])page_times[cs[tid]*5+3]=tick();
    }__syncthreads();
   }
   if(!tid)cuda::atomic_ref<U,cuda::thread_scope_device>(s[DONE]).fetch_add(1,cuda::memory_order_release);
   __syncthreads();
  }
 }
}

// Numerical gate calls exactly the same scoring helper as the resident search.
extern "C" __global__ void score_probe(const unsigned*cache,const int*slots_in,const int*enabled_in,const half*query,float*out,int path){
 __shared__ int cs[4],enabled[16];__shared__ half q[208];__shared__ float values[16],partial[48];
 int tid=threadIdx.x,b=blockIdx.x;
 if(tid<4)cs[tid]=slots_in[b*4+tid];
 if(tid<16){enabled[tid]=enabled_in[b*16+tid];values[tid]=0;}
 if(tid<208)q[tid]=tid<200?query[b*200+tid]:__float2half(0);
 __syncthreads();score_rows(cache,cs,enabled,q,values,partial,path,tid);__syncthreads();
 if(tid<16)out[b*16+tid]=values[tid];
}
extern "C" __global__ void page_probe(const U*source,const int*source_map,const half*q,U*cache,int*slots,U*flags,float*scores,U*tasks,U*nav,U*s,Q*pt,U*pi,int mode,int path){
 __shared__ int cs[4][4],en[4][16];__shared__ float val[4][16];int g=threadIdx.x/64,l=threadIdx.x%64;
 page_work(source,source_map,q,cache,slots,flags,scores,tasks,nav,s,pt,pi,12,mode,path,1,g,l,g,cs[g],en[g],val[g]);
}
