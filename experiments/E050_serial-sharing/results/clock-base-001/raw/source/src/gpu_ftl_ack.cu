// Offline *validation* of a captured SG3 mailbox. This is not a simulated
// time advance. The synchronous mailbox handles online progress separately.
using namespace gpu_ftl;
extern "C" __global__ void replay_validation(const PageCommand* sq, const u32* ack,
                                              const u32* starts, u32 n, u32* seen,
                                              u32* landed, u32* count, u32* first,
                                              u32* last, u32* errors) {
    u32 i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    u32 ticket=ack[i];
    if (ticket>=n || !Window::eligible(ticket,i)) { atomicOr(errors,1u); return; }
    auto cmd=sq[ticket];
    if (cmd.epoch<1 || cmd.epoch>32) { atomicOr(errors,2u); return; }
    u32 g=cmd.epoch-1, pages=starts[g+1]-starts[g];
    if (ticket<starts[g] || ticket>=starts[g+1] || !cmd.valid(g+1,pages)) {
        atomicOr(errors,4u); return;
    }
    auto addr=starts[g]+(cmd.destination%slot_pages);
    if (atomicCAS(seen+ticket,0,i+1)) { atomicOr(errors,8u); return; }
    if (atomicCAS(landed+addr,0,i+1)) { atomicOr(errors,16u); return; }
    atomicAdd(count+g,1u);
    atomicMin(first+g,i);
    atomicMax(last+g,i);
}
extern "C" __global__ void all_complete(const u32* starts, const u32* count, const u32* first,
                                        const u32* last, u32* errors) {
    u32 g=threadIdx.x;
    if (g>=32) return;
    if (count[g]!=starts[g+1]-starts[g]) atomicOr(errors,32u);
    if (g>=2 && last[g-2]>=first[g]) atomicOr(errors,64u);
}
