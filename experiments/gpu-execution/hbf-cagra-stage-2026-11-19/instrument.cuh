constexpr int NSTAGE=12,VCAP=8192;
__device__ unsigned long long* stage_ticks;
__device__ uint32_t* visit_ids;
__device__ uint32_t* visit_counts;
struct StageClock{
 unsigned long long* acc;unsigned long long last;int phase;
 __device__ StageClock(unsigned long long*p):acc(p),phase(0){if(!(threadIdx.x&31)){for(int i=0;i<NSTAGE;i++)acc[i]=0;last=clock64();}}
 __device__ __forceinline__ void mark(int next){if(!(threadIdx.x&31)){auto t=clock64();acc[phase]+=t-last;last=t;phase=next;}}
 __device__ __forceinline__ void sync(){int prev=phase;mark(8);__syncthreads();mark(prev);}
 __device__ void finish(int iterations){mark(11);if(!(threadIdx.x&31)){size_t c=blockIdx.x+gridDim.x*blockIdx.y;size_t base=(c*32+(threadIdx.x>>5))*NSTAGE;for(int i=0;i<NSTAGE;i++)stage_ticks[base+i]=acc[i];stage_ticks[base+11]=iterations;}}
};
__device__ __forceinline__ void log_visit(uint32_t id){size_t c=blockIdx.x+gridDim.x*blockIdx.y;uint32_t pos=atomicAdd(visit_counts+c*4,1u);if(pos<VCAP)visit_ids[c*VCAP+pos]=id;}
__device__ __forceinline__ void count_event(int kind){size_t c=blockIdx.x+gridDim.x*blockIdx.y;atomicAdd(visit_counts+c*4+kind,1u);}
