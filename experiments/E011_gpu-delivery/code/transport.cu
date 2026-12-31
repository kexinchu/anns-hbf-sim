// A GPU-resident list of 16-byte descriptors and a batch doorbell. Requests
// beyond the media credit limit wait in the software list, not in the device.
extern "C" __global__ void make_sq(const int* pages, const int* size, const int4* ranges,
                                   int nr, int4* sq, int epoch) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (nr) {
        if (i<nr) {
            int4 r=ranges[i];
            sq[i]=make_int4(r.x,r.y,r.z,epoch);
        }
    } else if (i<*size) {
        sq[i]=make_int4(pages[i],i,1,epoch);
    }
}
// Stream order guarantees that the SQ data is visible to this publishing block.
extern "C" __global__ void ring_doorbell(const int* size,int nr,int4* bell,int epoch) {
    if (threadIdx.x==0) {
        __threadfence_system();
        *bell=make_int4(epoch,nr?nr:*size,*size,0);
        __threadfence_system();
    }
}
// Local stand-in for a direct-placement receiver. Each 4 KiB slot is written
// exactly once; no second device read of the payload. Vectorized nonzero data.
extern "C" __global__ void receive_rate(uint4* dst,unsigned seed) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    unsigned v=(i^seed)*2654435761u;
    dst[i]=make_uint4(v,v^0xa500aa55u,~v,v*8191u);
}
// The emulated endpoint acknowledges each descriptor once, after payload
// visibility on the same stream. CQ records include the submitted epoch.
extern "C" __global__ void complete_sq(const int4* sq, const int4* bell, int2* cq) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<bell->y) {
        int4 d=sq[i];
        cq[i]=make_int2(d.w,(d.x>=0 && d.y>=0 && d.y+d.z<=bell->z)?d.z:-1);
    }
}
extern "C" __global__ void consume_cq(const int2* cq, const int4* bell, int* count,int epoch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=0;
    if (i<bell->y) {
        const int2 c=cq[i];
        n=(c.x==epoch && epoch==bell->x)?c.y:-1;
    }
    __shared__ int groups[32];
    int prefix=layout_exclusive(n,groups);
    if(threadIdx.x==blockDim.x-1) atomicAdd(count,prefix+n);
}
