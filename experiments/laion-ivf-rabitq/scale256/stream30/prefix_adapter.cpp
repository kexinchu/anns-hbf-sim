// Adapter for the pinned 30M cuVS IVF-RaBitQ kernel. The host-side search
// supplies the original, sorted nearest-list IDs and its live rotated-query
// workspace. Each call to prefix_scan advances a disjoint subset of them.
#include <cstdint>
#include <dlfcn.h>
#include <stdexcept>

#define SCAN_NAME "_ZN4cuvs9neighbors10ivf_rabitq6detail11SearcherGPU36SearchClusterQueryPairsQuantizeQueryERKNS2_6IVFGPUEPNS4_14GPUClusterMetaEPNS2_16ClusterQueryPairEmPKfSC_SC_mmPfPjbNS1_18threshold_strategyEfPKibNS1_15ip_variant_kindEjb"
using Fn = void(*)(void*,const void*,void*,void*,size_t,const float*,const float*,const float*,size_t,size_t,float*,uint32_t*,bool,uint8_t,float,const int*,bool,uint8_t,uint32_t,bool);
using Callback = int(*)(void*,const int*,float*,uint32_t*);
static Fn original;
static Callback report;
struct Context {
  void* self; const void* index; void* meta; size_t b;
  const float* query; const float* sum1; const float* sumb;
  size_t k; bool bits4; float scale; bool dynamic; uint8_t ip; uint32_t warm;
};

extern "C" int prefix_bind(void* library, Callback f) {
  original=reinterpret_cast<Fn>(dlsym(library,SCAN_NAME));
  report=f;
  return original ? 0 : -1;
}
extern "C" void prefix_scan(Context* c, void* pairs, int count, float* scores, uint32_t* ids) {
  // For k=512 the native short-only kernel exhaustively scores every code.
  original(c->self,c->index,c->meta,pairs,c->b,c->query,c->sum1,c->sumb,
           count,c->k,scores,ids,c->bits4,0,c->scale,nullptr,c->dynamic,c->ip,c->warm,true);
}
extern "C" void intercepted(void* self,const void* index,void* meta,void* pairs,size_t b,
  const float* q,const float* sum1,const float* sumb,size_t probes,size_t k,float* out_scores,
  uint32_t* out_ids,bool bits4,uint8_t strategy,float scale,const int* ranked,bool dynamic,
  uint8_t ip,uint32_t warm,bool major) __asm__(SCAN_NAME);

extern "C" void intercepted(void* self,const void* index,void* meta,void* pairs,size_t b,
  const float* q,const float* sum1,const float* sumb,size_t probes,size_t k,float* out_scores,
  uint32_t* out_ids,bool bits4,uint8_t strategy,float scale,const int* ranked,bool dynamic,
  uint8_t ip,uint32_t warm,bool major) {
  if (!original) throw std::runtime_error("prefix_bind must precede search");
  if (!report) {
    original(self,index,meta,pairs,b,q,sum1,sumb,probes,k,out_scores,out_ids,
             bits4,strategy,scale,ranked,dynamic,ip,warm,major);
    return;
  }
  if (probes!=480 || k!=512 || !ranked) throw std::runtime_error("unexpected query parameters");
  Context ctx{self,index,meta,b,q,sum1,sumb,k,bits4,scale,dynamic,ip,warm};
  if (report(&ctx,ranked,out_scores,out_ids)) throw std::runtime_error("prefix callback failed");
}

// Audit path returns every scored original ID from one designated list (with
// a second padding list when needed), using the same exhaustive 1-bit kernel.
extern "C" void prefix_scan_all(Context* c, void* pairs, int count, int k,
                                float* scores, uint32_t* ids) {
  if (k<=256) throw std::runtime_error("audit requires exhaustive kernel");
  original(c->self,c->index,c->meta,pairs,c->b,c->query,c->sum1,c->sumb,
           count,k,scores,ids,c->bits4,0,c->scale,nullptr,c->dynamic,c->ip,c->warm,true);
}
