// Dispatch only the exhaustive short-code CUDA launch in the pinned cuVS TU.
// Every other launch, including the final RAFT selection, retains its native stub.
#include <cstdint>
#include <cstdlib>
#include <cstdio>
struct Dim { unsigned x,y,z; };
extern "C" int cudaLaunchKernel(const void*, Dim, Dim, void**, size_t, void*);
extern "C" int cuLaunchKernel(void*, unsigned,unsigned,unsigned, unsigned,unsigned,unsigned,
                             unsigned,void*,void**,void**);
extern "C" void delta_short_stub();
static void* delta_function;
static void* workspace;
static void* events;
static float threshold;
static int batch;
static bool enabled;
#ifdef FAST_RESET
extern "C" int cudaMemsetAsync(void*,int,size_t,void*);
static unsigned epoch;
extern "C" void delta_epoch(unsigned value) { epoch=value; }
#endif
static unsigned long long hits;
extern "C" void delta_bind(void* func, void* state, void* ring, float gate, int b) {
  delta_function=func; workspace=state; events=ring; threshold=gate; batch=b;
}
extern "C" void delta_enable(int on) { enabled=on; }
extern "C" unsigned long long delta_hit_count() { return hits; }

extern "C" int delta_launch(const void* func, Dim grid, Dim block, void** args,
                             size_t shared, void* stream) {
  if (func != reinterpret_cast<void*>(&delta_short_stub) || !enabled)
    return cudaLaunchKernel(func,grid,block,args,shared,stream);
  ++hits;
  #ifdef FAST_RESET
  int err=cudaMemsetAsync(workspace,0,(1+batch+2048*batch)*sizeof(unsigned),stream);
  if (err) return err;
  void* delta_args[]={args[0],&workspace,&events,&threshold,&batch,&epoch};
#else
  void* delta_args[]={args[0],&workspace,&events,&threshold,&batch};
#endif
  return cuLaunchKernel(delta_function,grid.x,grid.y,grid.z,block.x,block.y,block.z,
                        shared,stream,delta_args,nullptr);
}
