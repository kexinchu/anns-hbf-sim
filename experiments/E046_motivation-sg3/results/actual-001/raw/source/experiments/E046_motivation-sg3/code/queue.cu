// E039 page commands. Materialize independent rounds offline with their wire epoch.
// One block owns each 256-command doorbell. No host address translation.
using namespace gpu_ftl;
extern "C" __global__ void submit(const u32 *pages, const u32 *cuts,
    const u32 *round, const u32 *first, PageCommand *sq, u32 *bells) {
    u32 k=blockIdx.x, r=round[k], b=cuts[r], n=cuts[r+1]-b;
    u32 i=first[k]+threadIdx.x;
    if(i<n) sq[b+i]=encode(pages[b+i],(r&1)*slot_pages+i,r+1);
    __syncthreads();
    if(!threadIdx.x) bells[k]=min(256u,n-first[k]);
}
extern "C" __global__ void complete(const PageCommand *sq, const u32 *cuts,
    const u32 *round, const u32 *first, const u32 *bells, u32 *cq, u32 *errors) {
    u32 k=blockIdx.x, r=round[k], b=cuts[r], n=cuts[r+1]-b;
    u32 i=first[k]+threadIdx.x;
    if(i<n) {
        // Reversed, finite test fixture within each 256-command completion block.
        u32 j=first[k]+bells[k]-1-threadIdx.x;
        PageCommand cmd=sq[b+j];
        Completion ack{b+j,(r&1)*slot_pages+j,r+1,0};
        if(!ack.matches(cmd,b+j,n)) atomicOr(errors,1u);
    }
    __syncthreads();
    if(!threadIdx.x)cq[k]=bells[k];
}
