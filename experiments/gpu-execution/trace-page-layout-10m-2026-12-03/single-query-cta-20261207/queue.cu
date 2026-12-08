#include <stdint.h>
#include <cuda/atomic>
__device__ unsigned exchange_state(unsigned*p,unsigned v){cuda::atomic_ref<unsigned,cuda::thread_scope_device> a(*p);if(v==0||v==2){unsigned old=a.load(cuda::memory_order_relaxed);a.store(v,cuda::memory_order_release);return old;}unsigned old=a.load(cuda::memory_order_acquire);a.store(v,cuda::memory_order_relaxed);return old;}
__device__ unsigned claim(unsigned*p){cuda::atomic_ref<unsigned,cuda::thread_scope_device> a(*p);unsigned old=a.load(cuda::memory_order_acquire);if(old==0)a.store(1,cuda::memory_order_relaxed);return old;}
struct Queue {unsigned head,tail,ring[128],batch[32];};
__device__ Queue rq;
extern "C" __global__ void reset_queue(){if(!threadIdx.x){rq.head=rq.tail=0;for(int i=0;i<32;i++)rq.batch[i]=i;}}
__device__ void dispatch(int p,unsigned*err,int check){int i=threadIdx.x;cuda::atomic_ref<unsigned,cuda::thread_scope_device> tail(rq.tail),head(rq.head);unsigned t=tail.load(cuda::memory_order_acquire),h=head.load(cuda::memory_order_relaxed);if(!i&&check&&t-h<(unsigned)p)atomicAdd(err,1);if(i<p)rq.batch[i]=rq.ring[(h+i)%128];__syncthreads();if(!i)head.store(h+p,cuda::memory_order_release);}
extern "C" __global__ void dispatch_once(int p,unsigned*err){dispatch(p,err,1);}
struct Desc {unsigned state,count,ids[3],pad[3];};
__device__ unsigned long long now(){unsigned long long a;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(a));return a;}
__device__ void reserve(Desc*d,int p,unsigned* credit,unsigned* err,int check){int i=threadIdx.x;if(i<p){unsigned old=claim(&d[i].state);if(check&&old!=0)atomicAdd(err,1);d[i].pad[0]=i;d[i].pad[1]=200;d[i].pad[2]=0;}if(threadIdx.x==0){unsigned old=atomicSub(credit,p);if(check&&old<(unsigned)p)atomicAdd(err,1);}}
__device__ void publish(Desc*d,int p,unsigned* credit,unsigned* err,int split,int check){int i=threadIdx.x;if(i<p){unsigned old=exchange_state(&d[i].state,2);if(check&&old!=1)atomicAdd(err,1);}cuda::atomic_ref<unsigned,cuda::thread_scope_device> tail(rq.tail),head(rq.head);unsigned t=tail.load(cuda::memory_order_relaxed),h=head.load(cuda::memory_order_acquire);if(!i&&check&&t-h+(unsigned)p>128)atomicAdd(err,1);if(i<p)rq.ring[(t+i)%128]=i;__syncthreads();if(!i){tail.store(t+p,cuda::memory_order_release);if(split)atomicAdd(credit,p);}}
extern "C" __global__ void producer_probe(Desc*d,int p,unsigned*credit,unsigned*err,unsigned long long*timings,int split,int loops){
 unsigned long long global_start=now(),clock_start=clock64();
 for(int k=0;k<loops;k++){__syncthreads();unsigned long long a=clock64();reserve(d,p,credit,err,1);__syncthreads();unsigned long long b=clock64();if(threadIdx.x==0)timings[k*3]=b-a;
 __syncthreads();a=clock64();publish(d,p,credit,err,split,1);__syncthreads();b=clock64();if(threadIdx.x==0)timings[k*3+1]=b-a;
 __syncthreads();a=clock64();dispatch(p,err,1);__syncthreads();b=clock64();if(!threadIdx.x)timings[k*3+2]=b-a;
 if(threadIdx.x<p){exchange_state(&d[threadIdx.x].state,0);if(!split)atomicAdd(credit,1);}__syncthreads();}
 if(threadIdx.x==0){timings[loops*3]=now()-global_start;timings[loops*3+1]=clock64()-clock_start;}
}
extern "C" __global__ void reserve_once(Desc*d,int p,unsigned*c,unsigned*e){reserve(d,p,c,e,1);}
extern "C" __global__ void publish_once(Desc*d,int p,unsigned*c,unsigned*e,int split){publish(d,p,c,e,split,1);}
__device__ float dot(const float*x,const float*q,unsigned row,int lane){float s=0;for(int j=lane;j<200;j+=32)s+=x[(unsigned long long)row*264+j]*q[j];for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);return s;}
extern "C" __global__ void acquire(Desc*d,int p,unsigned*err,int fresh,int check){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<p&&fresh){unsigned old=exchange_state(&d[rq.batch[i]].state,3);if(check&&old!=2)atomicAdd(err,1);}}
extern "C" __global__ void score_only(const float*x,const float*q,Desc*d,const unsigned*rows,float*out){int p=rq.batch[blockIdx.x],w=threadIdx.x/32,l=threadIdx.x%32;if(w<(int)d[p].count){unsigned id=d[p].ids[w];float s=dot(x,q,rows[id],l);if(!l)out[id]=s;}}
extern "C" __global__ void release(Desc*d,int p,unsigned*c,int split,int fresh){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<p&&fresh){exchange_state(&d[rq.batch[i]].state,0);if(!split)atomicAdd(c,1);}}
extern "C" __global__ void fused(const float*x,const float*q,Desc*d,const unsigned*rows,float*out,unsigned*c,unsigned*err,int split,int fresh,int check){
 int p=rq.batch[blockIdx.x],w=threadIdx.x/32,l=threadIdx.x%32;
 if(!threadIdx.x&&fresh){unsigned old=exchange_state(&d[p].state,3);if(check&&old!=2)atomicAdd(err,1);}__syncthreads();
 if(w<(int)d[p].count){unsigned id=d[p].ids[w];float s=dot(x,q,rows[id],l);if(!l)out[id]=s;}__syncthreads();
 if(!threadIdx.x&&fresh){exchange_state(&d[p].state,0);if(!split)cuda::atomic_ref<unsigned,cuda::thread_scope_device>(*c).fetch_add(1,cuda::memory_order_release);cuda::atomic_ref<unsigned,cuda::thread_scope_device>(d[p].pad[2]).store(1,cuda::memory_order_release);}
}

extern "C" __global__ void concurrent_gate(Desc*d,unsigned*err,int loops){
 if(threadIdx.x)return;unsigned spins=0;
 for(unsigned i=0;i<(unsigned)loops;i++){unsigned slot=i%4;cuda::atomic_ref<unsigned,cuda::thread_scope_device> a(d[slot].state);
 if(blockIdx.x==0){while(a.load(cuda::memory_order_acquire)!=0){if(++spins>10000000){atomicAdd(err,1);return;}}a.store(1,cuda::memory_order_relaxed);d[slot].ids[0]=i;d[slot].ids[1]=i^0x12345678u;d[slot].count=i+1;a.store(2,cuda::memory_order_release);}
 else{while(a.load(cuda::memory_order_acquire)!=2){if(++spins>10000000){atomicAdd(err,1);return;}}if(d[slot].ids[0]!=i||d[slot].ids[1]!=(i^0x12345678u)||d[slot].count!=i+1)atomicAdd(err,1);a.store(0,cuda::memory_order_release);}
 }
}

extern "C" __global__ void fifo_gate(Desc*d,unsigned*err,int loops){
 if(threadIdx.x)return;unsigned spins=0;
 cuda::atomic_ref<unsigned,cuda::thread_scope_device> head(rq.head),tail(rq.tail);
 for(unsigned i=0;i<(unsigned)loops;i++){
  unsigned slot=(i*7)%32;cuda::atomic_ref<unsigned,cuda::thread_scope_device> a(d[slot].state);
  if(!blockIdx.x){while(a.load(cuda::memory_order_acquire)!=0||i-head.load(cuda::memory_order_acquire)>=128){if(++spins>10000000){atomicAdd(err,1);return;}}d[slot].ids[0]=i;a.store(2,cuda::memory_order_release);rq.ring[i%128]=slot;tail.store(i+1,cuda::memory_order_release);}
  else{while(tail.load(cuda::memory_order_acquire)<=i){if(++spins>10000000){atomicAdd(err,1);return;}}unsigned got=rq.ring[i%128];if(got!=slot||a.load(cuda::memory_order_acquire)!=2||d[got].ids[0]!=i)atomicAdd(err,1);head.store(i+1,cuda::memory_order_release);a.store(0,cuda::memory_order_release);}
 }
}

extern "C" __global__ void observe_probe(Desc*d,int p,unsigned long long*stamp,unsigned long long*meta,unsigned*err){
 unsigned lane=threadIdx.x;unsigned long long origin=clock64(),ns=now(),cycles=0;bool seen=lane>=p;unsigned iter=0;
 while(true){if(lane<p&&!seen&&cuda::atomic_ref<unsigned,cuda::thread_scope_device>(d[lane].pad[2]).load(cuda::memory_order_acquire)==1){stamp[lane]=clock64()-origin;seen=true;}if(__all_sync(0xffffffff,seen))break;if(++iter>2000000){if(!lane)atomicAdd(err,1);return;}}
 if(!lane){meta[0]=now()-ns;meta[1]=clock64()-origin;meta[2]=iter;}
}
extern "C" __global__ void observe_cost(Desc*d,unsigned long long*tm,unsigned*out,int loops){
 unsigned lane=threadIdx.x;unsigned long long ns=now(),cs=clock64();
 for(int k=0;k<loops;k++){__syncwarp();unsigned long long a=clock64();bool done=cuda::atomic_ref<unsigned,cuda::thread_scope_device>(d[lane].pad[2]).load(cuda::memory_order_acquire)==1;unsigned mask=__ballot_sync(0xffffffff,done);if(!lane)*out=mask;__syncwarp();unsigned long long b=clock64();if(!lane)tm[k]=b-a;}
 if(!lane){tm[loops]=now()-ns;tm[loops+1]=clock64()-cs;}
}
extern "C" __global__ void reuse_gate(Desc*d,unsigned*err,int loops){
 // Producer CTA0 and score CTA1 overlap repeated generations on a single slot.
 if(blockIdx.x==0){if(threadIdx.x)return;unsigned spins=0;
  for(unsigned gen=1;gen<=unsigned(loops);gen++){auto state=cuda::atomic_ref<unsigned,cuda::thread_scope_device>(d[0].state);auto done=cuda::atomic_ref<unsigned,cuda::thread_scope_device>(d[0].pad[2]);while(state.load(cuda::memory_order_acquire)!=0){if(++spins>10000000){atomicAdd(err,1);return;}}d[0].ids[0]=gen;state.store(2,cuda::memory_order_release);while(done.load(cuda::memory_order_acquire)!=gen){if(++spins>10000000){atomicAdd(err,1);return;}}if(d[0].ids[1]!=gen*200u)atomicAdd(err,1);state.store(0,cuda::memory_order_release);}}
 else{for(unsigned gen=1;gen<=unsigned(loops);gen++){if(!threadIdx.x){auto state=cuda::atomic_ref<unsigned,cuda::thread_scope_device>(d[0].state);unsigned spins=0;while(state.load(cuda::memory_order_acquire)!=2||d[0].ids[0]!=gen){if(++spins>10000000){atomicAdd(err,1);return;}}}__syncthreads();if(threadIdx.x==31)d[0].ids[1]=gen*200u;__syncthreads();if(!threadIdx.x)cuda::atomic_ref<unsigned,cuda::thread_scope_device>(d[0].pad[2]).store(gen,cuda::memory_order_release);__syncthreads();}}
}
