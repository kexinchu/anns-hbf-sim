#pragma once
#include <stdint.h>
struct WaveInfo {int n,nd,done,error,round,cached;double control_us;};
struct Timing {double score_us,merge_us,span_us;};
extern "C" {
void gpu_create();
WaveInfo gpu_begin(int query,int extra);
WaveInfo gpu_next();
void gpu_pages(uint32_t* out);
Timing gpu_take(const uint32_t* pages,int n);
Timing gpu_finalize();
void gpu_answer(uint32_t* ids,int* hits,int* pages);
}
