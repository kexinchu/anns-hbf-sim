#include <cuda_fp16.h>
#include <mma.h>
#include <cuda/atomic>
#include <cub/block/block_radix_sort.cuh>
using namespace nvcuda;
using U=unsigned; using Q=unsigned long long;
constexpr U BAD=0xffffffffu; constexpr Q INF=~Q(0);
enum {EPOCH,FINISH,CURSOR,DONE,NTASK,NNAV,LOADED,NSCORE,ROUND,ERROR,NBEST,NPARENTS};
constexpr int STRIDE=5504,MAXROUND=128;
__device__ Q tick(){Q t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__device__ U acquire(U*p){return cuda::atomic_ref<U,cuda::thread_scope_device>(*p).load(cuda::memory_order_acquire);}
__device__ void release(U*p,U v){cuda::atomic_ref<U,cuda::thread_scope_device>(*p).store(v,cuda::memory_order_release);}
__device__ Q key(float x,U id){U u=__float_as_uint(x);U z=(u&0x80000000u)?~u:(u^0x80000000u);return(Q(~z)<<32)|id;}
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
  if(!tid){stamps[1]=tick();release(s+FINISH,1);}
 }else{
  __shared__ __align__(32) half a[16*208],b[208*16];__shared__ __align__(32) float c[256];
  __shared__ U ids[16],pids[TILE];__shared__ int cs[TILE],fresh[TILE],start,npage,epoch,any_score;__shared__ float values[16];__shared__ int enabled[16];
  for(int i=tid;i<208*16;i+=256)b[i]=i/16<200?__float2half(query[i/16]):__float2half(0);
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
     if(tensor&&any_score){
      for(int i=tid;i<16*208;i+=256){int row=i/208,j=i%208;a[i]=(enabled[row]&&j<200)?((half*)(cache+(size_t)cs[row/3]*1024))[(row%3)*528+j]:__float2half(0);}
      __syncthreads();if(warp==0){wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> fa;wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> fb;wmma::fragment<wmma::accumulator,16,16,16,float> fc;wmma::fill_fragment(fc,0.0f);
       #pragma unroll
       for(int k=0;k<208;k+=16){wmma::load_matrix_sync(fa,a+k,208);wmma::load_matrix_sync(fb,b+k*16,16);wmma::mma_sync(fc,fa,fb,fc);}wmma::store_matrix_sync(c,fc,16,wmma::mem_row_major);__syncwarp();if(lane<16)values[lane]=c[lane*16];
      }
     }else{
      for(int row=warp;row<16;row+=8)if(enabled[row]){float sum=0;const half*x=(half*)(cache+(size_t)cs[row/3]*1024)+(row%3)*528;for(int j=lane;j<200;j+=32)sum+=__half2float(x[j])*__half2float(b[j*16]);for(int k=16;k;k/=2)sum+=__shfl_down_sync(0xffffffff,sum,k);if(!lane)values[row]=sum;}
     }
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
