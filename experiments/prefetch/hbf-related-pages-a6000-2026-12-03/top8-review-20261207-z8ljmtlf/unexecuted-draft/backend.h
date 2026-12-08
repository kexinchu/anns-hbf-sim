#pragma once
#include <stdint.h>
struct WaveInfo {int n,nd,done,error,round,cached;double control_us;};
struct FreshInfo {uint64_t best;uint32_t source,pages[64];uint64_t sequence;uint32_t source_count,sources[8];};
extern "C" void gpu_fresh(int slot,FreshInfo*out);
struct Timing {double score_us,merge_us,span_us;};
extern "C" {
void gpu_mode(int mode);
void gpu_demand_wave(int n);
int gpu_pending_spec();
void gpu_create();
void gpu_create_slots(int n);
void gpu_use(int slot);
// kind:0=score,1=final wave merge. Distinct slots execute concurrently in a
// CUDA graph of independent child graphs. Returns measured batch duration;
// done_us are individual completion offsets from the common batch start.
double gpu_batch(int kind,int count,const int* slots,const uint32_t* const* pages,const int* sizes,Timing* timing,double* done_us,const int* mandatory=nullptr);
double gpu_control_batch(int initial,int count,const int* slots,const int* queries,int extra,WaveInfo* out);
WaveInfo gpu_begin(int query,int extra);
WaveInfo gpu_next();
void gpu_pages(uint32_t* out);
Timing gpu_take(const uint32_t* pages,int n);
Timing gpu_finalize();
void gpu_metrics(int* out);
void gpu_answer(uint32_t* ids,int* hits,int* pages);
}
