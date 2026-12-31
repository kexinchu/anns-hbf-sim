// One resident gate and ticket counter per query. All candidates under the
// gate take a ticket, including hot vectors. At most 511 better-scoring
// vectors precede a winner in the linearization order of this counter.
struct PageEvent {
  unsigned page;
  unsigned pid;
  float score;
  unsigned epoch;
  unsigned long long ready_ns;
};
__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}
extern "C" __global__ void clock_sample(unsigned long long* dst) {
  dst[0]=global_ns();
}
__device__ __forceinline__ void maybe_publish(float score, unsigned pid, unsigned q,
                                             unsigned* state, PageEvent* events,
                                             float gate, unsigned batch
#ifdef FAST_RESET
                                             ,unsigned epoch
#endif
                                             ) {
  if (!(score < gate)) return;
  unsigned ticket=atomicAdd(state + 1 + q,1u);
  if (ticket>=512 || pid<6500000u) return;
  const unsigned page=7500000u + (pid >> 3);
  // Load at most 1/4. Zero is the unused marker. A duplicate physical
  // page is claimed by exactly one CTA across the whole microbatch.
  unsigned *hash=state+1+batch;
  const unsigned mask=2048*batch-1;
  unsigned pos=(page*2654435761u)&mask;
  for (;;) {
    unsigned seen=atomicCAS(hash+pos,0u,page);
    if (seen==page) return;
    if (seen==0) break;
    pos=(pos+1)&mask;
  }
  PageEvent& slot=events[q*512+ticket];
  slot.page=page;
#ifdef DELTA_AUDIT
  slot.pid=pid;
  slot.score=score;
#endif
  // Single-producer slot. Host polls this epoch with an acquire load.
#ifndef FAST_RESET
  unsigned epoch=*state;
#endif
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&slot.epoch),"r"(epoch) : "memory");
  // Page and metadata are host-visible before taking this timestamp.
  // The final timestamp is diagnostic. It does not gate the next CTA.
  __threadfence_system();
  slot.ready_ns=global_ns();
}
