// Host-mapped queues with a single producer and consumer per field. System
// scope is required here. Release stores are paired with CPU acquire loads.
using namespace gpu_ftl;
__device__ u32 acquire(const u32* p) {
    u32 v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ void put(u32* p,u32 v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p),"r"(v):"memory");
}
__device__ unsigned long long timer() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}
// Only the producer's stream waits on the previous generation. CUDA can
// enqueue all 16 batches without reading or sizing any host-visible counter.
extern "C" __global__ void gate(u32* ctl,u32* starts,const u32* header,u32 epoch,u32* err) {
    if(acquire(ctl+2)){*err|=1u<<31;return;}
    auto start=timer();
    while(epoch>2 && acquire(ctl+9+(epoch-1)%2)<epoch-2) {
        if(acquire(ctl+2)){*err|=1u<<31;return;}
        if(timer()-start>120000000000ull){*err|=1u<<31;put(ctl+2,1);return;}
        __nanosleep(500);
    }
    if(*err || !header[0] || header[0]>slot_pages){*err|=1u<<31;put(ctl+2,2);return;}
    put(starts+epoch,starts[epoch-1]+header[0]);
    put(ctl+32+epoch,header[0]);
}
// The CPU only supplies the virtual device's ACK stream and the simulated
// score completion signal. The GPU validates completions, issues credit
// returns, and gives a slot back only after both signals.
extern "C" __global__ void complete(u32* ctl,const PageCommand* sq,const Completion* ring,
                                   const u32* starts,u32* seen,u32* record) {
    u32 count=0,retired=0;
    auto last=timer();
    while(retired<32) {
        u32 end=acquire(ctl);
        if(acquire(ctl+2))return;
        if(end-count>credit_limit){put(ctl+2,3);return;}
        while(count<end){
            Completion c=ring[count%credit_limit];
            u32 e=c.epoch;
            if(!e || e>32 || !Window::eligible(c.ordinal,count)) {put(ctl+2,4);return;}
            u32 finish=acquire(starts+e), begin=acquire(starts+e-1), n=finish-begin;
            if(c.ordinal<begin || c.ordinal>=finish || !n || n>slot_pages){put(ctl+2,5);return;}
            u32 j=(e-1)%2;
            PageCommand p=sq[j*slot_pages+c.ordinal-begin];
            if(!c.matches(p,c.ordinal,n) || seen[c.destination]>=e){put(ctl+2,6);return;}
            seen[c.destination]=e;
            if(++record[e-1]==n)put(ctl+4+j,e);
            ++count;
        }
        if(count!=acquire(ctl+1)){put(ctl+1,count);last=timer();}
        for(u32 j=0;j<2;++j){
            u32 e=acquire(ctl+6+j);
            if(e>acquire(ctl+9+j)){
                if(e!=acquire(ctl+4+j) || e!=acquire(ctl+9+j)+(!acquire(ctl+9+j)?j+1:2)){
                    put(ctl+2,7);return;
                }
                put(ctl+9+j,e);
                put(ctl+8,++retired);
                last=timer();
            }
        }
        if(timer()-last>120000000000ull){put(ctl+2,8);return;}
        if(count==end)__nanosleep(100);
    }
}

// A warp copies a real 4 KiB payload into the receiving slot. Lane 0
// owns the ring indices. The system-scope release follows the warp barrier.
extern "C" __global__ void land(u32* ctl,const PageCommand* sq,const Completion* ring,
                        const u32* starts,u32* seen,u32* record,const uint4* payload,uint4* slots) {
    u32 count=0, retired=0;
    auto last=timer();
    while(retired<32) {
        u32 end=__shfl_sync(~0u,threadIdx.x?0:acquire(ctl),0);
        if(__shfl_sync(~0u,threadIdx.x?0:acquire(ctl+2),0))return;
        if(end-count>credit_limit){if(!threadIdx.x)put(ctl+2,3);return;}
        while(count<end) {
            u32 code=0,dest=0,epoch=0,n=0;
            if(!threadIdx.x) {
                auto c=ring[count%credit_limit];
                epoch=c.epoch;dest=c.destination;
                if(!epoch || epoch>32 || !Window::eligible(c.ordinal,count)) code=4;
                else {
                    u32 finish=acquire(starts+epoch),first=acquire(starts+epoch-1);
                    n=finish-first;
                    if(c.ordinal<first || c.ordinal>=finish || !n || n>slot_pages)code=5;
                    else {
                        PageCommand p=sq[((epoch-1)%2)*slot_pages+c.ordinal-first];
                        if(!c.matches(p,c.ordinal,n) || seen[dest]>=epoch)code=6;
                    }
                }
                if(code)put(ctl+2,code);
            }
            if(__shfl_sync(~0u,code,0))return;
            dest=__shfl_sync(~0u,dest,0);
            __syncwarp(); // propagate lane 0's CQ acquire before all payload loads
            for(u32 i=threadIdx.x;i<256;i+=32)
                slots[dest*256+i]=payload[(count%credit_limit)*256+i];
            __syncwarp();
            if(!threadIdx.x){
                seen[dest]=epoch;
                if(++record[epoch-1]==n)put(ctl+4+(epoch-1)%2,epoch);
            }
            ++count;
        }
        if(!threadIdx.x){
            if(count!=acquire(ctl+1)){put(ctl+1,count);last=timer();}
            for(u32 j=0;j<2;++j){
                u32 modeled=acquire(ctl+6+j),actual=acquire(ctl+11+j),prior=acquire(ctl+9+j);
                if(modeled>prior && actual>prior){
                    if(modeled!=actual || actual!=acquire(ctl+4+j) || actual!=prior+(prior?2:j+1)){
                        put(ctl+2,7);break;
                    }
                    put(ctl+9+j,actual);put(ctl+8,++retired);last=timer();
                }
            }
            if(timer()-last>120000000000ull)put(ctl+2,8);
        }
        retired=__shfl_sync(~0u,retired,0);
        __nanosleep(100);
    }
}
extern "C" __global__ void wait_data(u32* ctl,u32 epoch,u32* err) {
    u32 j=(epoch-1)%2;
    auto start=timer();
    while(acquire(ctl+4+j)<epoch) {
        if(acquire(ctl+2)){*err|=1u<<31;return;}
        if(timer()-start>120000000000ull){*err|=1u<<31;put(ctl+2,9);return;}
        __nanosleep(500);
    }
}
extern "C" __global__ void result_done(u32* ctl,u32 epoch,const u32* err) {
    if(!*err && !acquire(ctl+2))put(ctl+11+(epoch-1)%2,epoch);
}
