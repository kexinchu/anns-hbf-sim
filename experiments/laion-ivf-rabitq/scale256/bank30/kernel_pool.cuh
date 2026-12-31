// One cold winner from each of four disjoint short-score stripes in this list.
// All scores and PIDs come from this CTA's original scoring loop.
__device__ __noinline__ void bank_pool_epilogue(
    ComputeInnerProductsKernelParams p, uint32_t offset, unsigned length,
    unsigned query, unsigned batch, unsigned epoch, unsigned* state, PageEvent* ring) {
  const unsigned tid=threadIdx.x;
  const unsigned warp=tid>>5,lane=tid&31;
  const unsigned group=blockIdx.x/480;
  __shared__ float warp_scores[32];
  __shared__ unsigned warp_pids[32];
  float best=__int_as_float(0x7f800000);
  unsigned winner=~0u;
  for (unsigned i=tid;i<length;i+=blockDim.x) {
    unsigned pid=p.d_topk_pids[offset+i];
    float d=p.d_topk_dists[offset+i];
    if (pid>=6500000u && (d<best || (d==best && pid<winner))) {best=d;winner=pid;}
  }
  for(unsigned step=16;step;step>>=1) {
    float val=__shfl_down_sync(0xffffffff,best,step);
    unsigned id=__shfl_down_sync(0xffffffff,winner,step);
    if(val<best || (val==best && id<winner)){best=val;winner=id;}
  }
  if(!lane){warp_scores[warp]=best;warp_pids[warp]=winner;}
  __syncthreads();
  if(tid<4){
    float d=__int_as_float(0x7f800000);
    unsigned pid=~0u;
    for(unsigned w=tid;w<(blockDim.x>>5);w+=4) {
      if(warp_scores[w]<d || (warp_scores[w]==d && warp_pids[w]<pid)){
        d=warp_scores[w];pid=warp_pids[w];
      }
    }
    PageEvent& slot=ring[2048+4*blockIdx.x+tid];
    slot.pid=pid;slot.score=d;slot.page=(pid==~0u?0:7500000u+(pid>>3));slot.epoch=query;
  }
  __syncthreads();
  if(tid==0){
    // Make this CTA's PCIe writes visible before its completion joins the
    // fixed group. The last CTA release-publishes the descriptor to the CPU.
    __threadfence_system();
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old)
                 : "l"(state+1+batch+2048*batch+group) : "memory");
    if(old==479){
      PageEvent& doorbell=ring[2048+1920*4+group];
      doorbell.ready_ns=global_ns();
      asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&doorbell.epoch),"r"(epoch) : "memory");
    }
  }
}
