// Untimed transport fixture. Stage real SPANN records once per batch and use the
// GPU-produced SQ and doorbell to populate a bounded destination tile.
extern "C" __global__ void stage_records(const unsigned* input, const int4* plans,
    const int* physical, const int* canonical, unsigned* written, unsigned* backing) {
    int4 plan = plans[blockIdx.x];
    int lane = threadIdx.x % 32;
    for (int r=threadIdx.x/32; r<plan.y; r+=blockDim.x/32) {
        int p = physical[plan.z+r];
        unsigned mask = 1u << (p&31);
        unsigned win = lane == 0 && !(atomicOr(written+(p>>5),mask)&mask);
        if (!__shfl_sync(~0u,win,0)) continue;
        const unsigned* src = input + plan.x*1024 + r*257 + 1;
        unsigned* dst = backing + (size_t(canonical[p>>2])*4+(p&3))*256;
        for (int j=lane;j<256;j+=32) dst[j]=src[j];
    }
}

extern "C" __global__ void receive_rows(const int4* commands, const int4* ready, int ordinal,
    int epoch, int base, int count, const int* canonical, const unsigned* backing,
    unsigned* returned, int* errors, int source_base, int source_count) {
    // Each warp delivers one command. Descriptors carry the global destination
    // slot, so a bad or prematurely exposed descriptor fails before scoring.
    int relative=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(relative>=count) return;
    int lane=threadIdx.x&31, global=base+relative;
    int4 signal=ready[ordinal], d=commands[global];
#ifdef OCP_HBF_SQ
    auto addr=hbf32::decode(d.x,d.z);
    int page=fixture_page(addr), first=addr.first_lane, width=addr.width;
    bool valid=hbf32::valid(d.x,d.z) && addr.block<fixture_blocks;
#else
    int page=d.x>>5, first=(d.x>>3)&3, width=d.x&7;
    bool valid=d.z==1 && page>=0 && page<7500000;
#endif
    if(signal.x!=epoch || signal.y<=global || d.w!=epoch || !valid || d.y<base ||
       d.y>=base+count || first+width>4 || width<1) {
        if(!lane) atomicAdd(errors,1);
        return;
    }
    int source=canonical[page]-source_base;
    if(source<0 || source>=source_count) {if(!lane) atomicAdd(errors,1); return;}
    for(int row=first;row<first+width;++row) {
        const unsigned* src=backing+(size_t(source)*4+row)*256;
        unsigned* dst=returned+(size_t(d.y-base)*4+row)*256;
        for(int j=lane;j<256;j+=32) dst[j]=src[j];
    }
}

extern "C" __global__ void score_tile(const half* returned, const int* physical,
    const int* order, const int* slot, const unsigned char* query_ids, const float* queries,
    int base, int count, int refs, float* distances, int* errors) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=refs) return;
    int ref=order[i], p=physical[ref], tile_slot=slot[p>>2]-base;
    if(tile_slot<0 || tile_slot>=count) {if(!(threadIdx.x&31)) atomicAdd(errors,1); return;}
    float d=sqdist(returned+(size_t(tile_slot)*4+(p&3))*512,queries+query_ids[ref]*512);
    if(!(threadIdx.x&31)) distances[ref]=d;
}
