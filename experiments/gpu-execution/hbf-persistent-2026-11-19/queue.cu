#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cub/block/block_radix_sort.cuh>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdio>
using LL=long long;
constexpr unsigned CAP=32768;
struct alignas(64) Request {int seq,done,lo,b,stop;};
struct Task {int op,r,tile;};
struct State {unsigned long long ticket;unsigned head,tail;int completed,stop,lo,b,seq;int counts[128];unsigned ready[CAP];Task tasks[CAP];};
struct Params {const __nv_bfloat16* x;const LL* ids;float* q;float* ds;LL* out;Request* req;float* hq;LL* hout;State* state;};
using Sort=cub::BlockRadixSort<unsigned long long,256,4>;
__device__ unsigned long long key(float v,int i){unsigned b=__float_as_uint(v);b=(b&0x80000000u)?~b:(b^0x80000000u);return ((unsigned long long)b<<32)|(unsigned)i;}
__device__ void dot_body(Params p,int lo,int r,int tile){int l=threadIdx.x%32,i=tile*8+threadIdx.x/32;float s=0;for(int j=l;j<200;j+=32)s=fmaf(__bfloat162float(p.x[((size_t)(lo+r)*1024+i)*200+j]),p.q[r*200+j],s);for(int k=16;k;k/=2)s+=__shfl_down_sync(0xffffffff,s,k);if(l==0)p.ds[r*1024+i]=-s;}
__device__ void select_body(Params p,int lo,int r,Sort::TempStorage&temp,bool hostout){unsigned long long v[4];int t=threadIdx.x;
 #pragma unroll
 for(int j=0;j<4;j++)v[j]=key(p.ds[r*1024+t*4+j],t*4+j);Sort(temp).Sort(v);
 #pragma unroll
 for(int j=0;j<4;j++)if(t*4+j<10){LL id=p.ids[(lo+r)*1024+(unsigned)v[j]];if(hostout)p.hout[r*10+t*4+j]=id;else p.out[r*10+t*4+j]=id;}}
__global__ void dots(Params p,const int*meta){dot_body(p,meta[0],blockIdx.y,blockIdx.x);}
__global__ void selects(Params p,const int*meta){__shared__ Sort::TempStorage temp;select_body(p,meta[0],blockIdx.x,temp,false);}
__device__ void publish(State*s,unsigned pos,Task t){s->tasks[pos%CAP]=t;cuda::atomic_ref<unsigned,cuda::thread_scope_device>(s->ready[pos%CAP]).store(pos+1,cuda::memory_order_release);}
__global__ void persistent_old(Params p){
 __shared__ int lo,b,seq,stop;__shared__ unsigned start,job;__shared__ Task task;__shared__ Sort::TempStorage temp;
 if(blockIdx.x==0){int seen=0;while(true){if(threadIdx.x==0){seq=cuda::atomic_ref<int,cuda::thread_scope_system>(p.req->seq).load(cuda::memory_order_acquire);stop=p.req->stop;lo=p.req->lo;b=p.req->b;}__syncthreads();if(stop){if(threadIdx.x==0)atomicExch(&p.state->stop,1);return;}if(seq!=seen){
  for(int i=threadIdx.x;i<b*200;i+=256)p.q[i]=p.hq[i];for(int r=threadIdx.x;r<b;r+=256)p.state->counts[r]=0;if(threadIdx.x==0){p.state->completed=0;p.state->lo=lo;p.state->b=b;p.state->seq=seq;start=atomicAdd(&p.state->tail,b*128);}__threadfence();__syncthreads();
  for(unsigned i=threadIdx.x;i<(unsigned)b*128;i+=256)publish(p.state,start+i,Task{0,(int)i/128,(int)i%128});seen=seq;
 }__syncthreads();__nanosleep(128);} }
 while(true){if(threadIdx.x==0){job=0xffffffffu;stop=atomicAdd(&p.state->stop,0);unsigned h=atomicAdd(&p.state->head,0);if(cuda::atomic_ref<unsigned,cuda::thread_scope_device>(p.state->ready[h%CAP]).load(cuda::memory_order_acquire)==h+1&&atomicCAS(&p.state->head,h,h+1)==h){job=h;task=p.state->tasks[h%CAP];lo=p.state->lo;b=p.state->b;seq=p.state->seq;}}__syncthreads();if(stop)return;if(job==0xffffffffu){__nanosleep(64);continue;}
 if(task.op==0){dot_body(p,lo,task.r,task.tile);__threadfence();__syncthreads();if(threadIdx.x==0&&atomicAdd(&p.state->counts[task.r],1)==127){unsigned pos=atomicAdd(&p.state->tail,1);publish(p.state,pos,Task{1,task.r,0});}}
 else{select_body(p,lo,task.r,temp,true);if(threadIdx.x<3)__threadfence_system();__syncthreads();if(threadIdx.x==0&&atomicAdd(&p.state->completed,1)==b-1)cuda::atomic_ref<int,cuda::thread_scope_system>(p.req->done).store(seq,cuda::memory_order_release);}
 __syncthreads();
 }
}
__global__ void persistent(Params p){
 __shared__ int lo,b,seq,stop,last;__shared__ unsigned begin;__shared__ Sort::TempStorage temp;
 if(blockIdx.x==0){int seen=0;while(true){if(threadIdx.x==0){seq=cuda::atomic_ref<int,cuda::thread_scope_system>(p.req->seq).load(cuda::memory_order_acquire);stop=p.req->stop;lo=p.req->lo;b=p.req->b;}__syncthreads();if(stop){if(threadIdx.x==0)atomicExch(&p.state->stop,1);return;}if(seq!=seen){
 for(int i=threadIdx.x;i<b*200;i+=256)p.q[i]=p.hq[i];for(int r=threadIdx.x;r<b;r+=256)p.state->counts[r]=0;
 if(threadIdx.x==0){p.state->completed=0;p.state->lo=lo;p.state->b=b;p.state->seq=seq;}__threadfence();__syncthreads();
 if(threadIdx.x==0)cuda::atomic_ref<unsigned long long,cuda::thread_scope_device>(p.state->ticket).store((unsigned long long)seq<<32,cuda::memory_order_release);seen=seq;
 }__syncthreads();__nanosleep(128);}}
 unsigned exhausted=0;
 while(true){if(threadIdx.x==0){stop=atomicAdd(&p.state->stop,0);auto a=cuda::atomic_ref<unsigned long long,cuda::thread_scope_device>(p.state->ticket);auto v=a.load(cuda::memory_order_acquire);begin=0xffffffffu;
 if(unsigned(v>>32)!=exhausted){v=a.fetch_add(8,cuda::memory_order_acq_rel);seq=v>>32;lo=p.state->lo;b=p.state->b;begin=(unsigned)v;if(begin>=(unsigned)b*128){exhausted=seq;begin=0xffffffffu;}}}__syncthreads();if(stop)return;if(begin==0xffffffffu){__nanosleep(64);continue;}
 for(unsigned i=begin;i<begin+8&&i<(unsigned)b*128;i++){int r=i/128;dot_body(p,lo,r,i%128);__threadfence();__syncthreads();if(threadIdx.x==0)last=atomicAdd(&p.state->counts[r],1)==127;__syncthreads();if(last){select_body(p,lo,r,temp,true);if(threadIdx.x<3)__threadfence_system();__syncthreads();if(threadIdx.x==0&&atomicAdd(&p.state->completed,1)==b-1)cuda::atomic_ref<int,cuda::thread_scope_system>(p.req->done).store(seq,cuda::memory_order_release);}__syncthreads();}
 }
}
struct Context {Params p;Request* req;float* hq;LL* hout;int* hm;int* dm;cudaStream_t io,worker;cudaGraph_t graph[3];cudaGraphExec_t exec[3];int sequence;};
static int err(cudaError_t e){if(e){fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e));return e;}return 0;}
extern "C" void* create(const unsigned short* x,const LL*ids,int nq){Context*c=new Context{};cudaStreamCreateWithFlags(&c->io,cudaStreamNonBlocking);cudaStreamCreateWithFlags(&c->worker,cudaStreamNonBlocking);
 cudaMalloc((void**)&c->p.x,(size_t)nq*1024*200*2);cudaMemcpy((void*)c->p.x,x,(size_t)nq*1024*200*2,cudaMemcpyHostToDevice);cudaMalloc((void**)&c->p.ids,(size_t)nq*1024*8);cudaMemcpy((void*)c->p.ids,ids,(size_t)nq*1024*8,cudaMemcpyHostToDevice);
 cudaMalloc((void**)&c->p.q,128*200*4);cudaMalloc((void**)&c->p.ds,128*1024*4);cudaMalloc((void**)&c->p.out,128*10*8);cudaMalloc((void**)&c->dm,4);cudaMalloc((void**)&c->p.state,sizeof(State));
 cudaHostAlloc(&c->req,sizeof(Request),cudaHostAllocMapped);cudaHostAlloc(&c->hq,128*200*4,cudaHostAllocMapped);cudaHostAlloc(&c->hout,128*10*8,cudaHostAllocMapped);cudaHostAlloc(&c->hm,4,cudaHostAllocDefault);
 cudaHostGetDevicePointer(&c->p.req,c->req,0);cudaHostGetDevicePointer(&c->p.hq,c->hq,0);cudaHostGetDevicePointer(&c->p.hout,c->hout,0);
 if(err(cudaGetLastError()))return nullptr;return c;}
static void ordinary(Context*c,int b){cudaMemcpyAsync(c->dm,c->hm,4,cudaMemcpyHostToDevice,c->io);cudaMemcpyAsync(c->p.q,c->hq,b*200*4,cudaMemcpyHostToDevice,c->io);dots<<<dim3(128,b),256,0,c->io>>>(c->p,c->dm);selects<<<b,256,0,c->io>>>(c->p,c->dm);cudaMemcpyAsync(c->hout,c->p.out,b*10*8,cudaMemcpyDeviceToHost,c->io);}
extern "C" int setup(void*ctx,int mode,int b,int workers,double*init_us){auto*c=(Context*)ctx;auto t=std::chrono::steady_clock::now();int k=b==1?0:b==32?1:2;
 if(mode==1&&!c->exec[k]){cudaStreamBeginCapture(c->io,cudaStreamCaptureModeGlobal);ordinary(c,b);cudaStreamEndCapture(c->io,&c->graph[k]);cudaGraphInstantiate(&c->exec[k],c->graph[k],nullptr,nullptr,0);}
 if(mode==2){int active=0,dev=0;cudaDeviceProp prop;cudaGetDevice(&dev);cudaGetDeviceProperties(&prop,dev);cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,persistent,256,0);if(workers+1>active*prop.multiProcessorCount)return -3;cudaMemset(c->p.state,0,sizeof(State));memset(c->req,0,sizeof(Request));c->sequence=0;persistent<<<workers+1,256,0,c->worker>>>(c->p);}
 *init_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();return err(cudaGetLastError());}
extern "C" int execute(void*ctx,int mode,int b,int n,const float*queries,const int*starts,double*times,LL*answers){auto*c=(Context*)ctx;int k=b==1?0:b==32?1:2;
 for(int j=0;j<n;j++){int lo=starts[j];auto t=std::chrono::steady_clock::now();memcpy(c->hq,queries+(size_t)lo*200,b*200*4);*c->hm=lo;
 if(mode==0){ordinary(c,b);if(err(cudaStreamSynchronize(c->io)))return -1;}
 else if(mode==1){cudaGraphLaunch(c->exec[k],c->io);if(err(cudaStreamSynchronize(c->io)))return -1;}
 else{int seq=++c->sequence;c->req->lo=lo;c->req->b=b;std::atomic_ref<int>(c->req->seq).store(seq,std::memory_order_release);while(std::atomic_ref<int>(c->req->done).load(std::memory_order_acquire)!=seq){if(std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()>5){c->req->stop=1;return -2;}}}
 times[j]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();memcpy(answers+(size_t)j*b*10,c->hout,b*10*8);
 }return 0;}
extern "C" int stop(void*ctx,int mode){auto*c=(Context*)ctx;if(mode==2){c->req->stop=1;std::atomic_ref<int>(c->req->seq).fetch_add(1,std::memory_order_release);return err(cudaStreamSynchronize(c->worker));}return 0;}
