// Appended to the original module to share sqdist, key and its exact reduction order.
__device__ __forceinline__ Key warp_sort(Key value, bool descending) {
    const unsigned lane=threadIdx.x & 31;
    #pragma unroll
    for (int span=2; span<=32; span*=2) {
        #pragma unroll
        for (int step=span/2; step; step/=2) {
            Key other=__shfl_xor_sync(0xffffffff, value, step);
            bool high=((lane & step)!=0) ^ ((lane & span)!=0) ^ descending;
            value=high ? max(value,other) : min(value,other);
        }
    }
    return value;
}

extern "C" __global__ void warp_tile(const unsigned char* image, const float* q,
        const int4* list, const int* ends, int nlists, Key* result) {
    const int tile=blockIdx.x;
    const int lane=threadIdx.x & 31;
    const int warp=threadIdx.x >> 5;
    __shared__ Key scores[TILE];
    __shared__ int selected;
    if (threadIdx.x==0) {
        int lo=0, hi=nlists;
        while (lo<hi) {
            int mid=(lo+hi)/2;
            if (ends[mid]<=tile) lo=mid+1;
            else hi=mid;
        }
        selected=lo;
    }
    __syncthreads();
    const int4 meta=list[selected];
    const int begin=(tile-(selected ? ends[selected-1] : 0))*TILE;
    const unsigned char* base=image+size_t(meta.x)*4096;
    for (int row=warp; row<TILE; row+=blockDim.x/32) {
        Key v=EMPTY;
        if (begin+row<meta.y) {
            const unsigned char* rec=base+size_t(begin+row)*1028;
            float d=sqdist((const half*)(rec+4),q+meta.z*512);
            if (lane==0) v=key(d,*(const unsigned*)rec);
        }
        if (lane==0) scores[row]=v;
    }
    __syncthreads();
    // Two sorted halves in opposite order form a bitonic sequence. The lower
    // half after one compare-exchange contains all 10 answers for this tile.
    if (warp<2) scores[threadIdx.x]=warp_sort(scores[threadIdx.x],warp==1);
    __syncthreads();
    if (warp==0) {
        Key v=min(scores[lane],scores[32+lane]);
        #pragma unroll
        for (int step=16;step;step/=2) {
            Key other=__shfl_xor_sync(0xffffffff,v,step);
            v=(lane & step) ? max(v,other) : min(v,other);
        }
        if (lane<K) result[tile*K+lane]=v;
    }
}

__device__ __forceinline__ Key warp_minimum(Key x) {
    #pragma unroll
    for (int step=16; step; step/=2) x=min(x,__shfl_xor_sync(0xffffffff,x,step));
    return x;
}

extern "C" __global__ void warp_list(const Key* values,const int* ends,Key* out) {
    __shared__ Key minima[4];
    const int list=blockIdx.x;
    const int lo=(list ? ends[list-1] : 0)*K, hi=ends[list]*K;
    const int lane=threadIdx.x & 31;
    Key prev=EMPTY;
    for (int k=0;k<K;k++) {
        Key best=EMPTY;
        for (int j=lo+threadIdx.x; j<hi; j+=blockDim.x) {
            Key v=values[j];
            if (k==0 || v>prev) best=min(best,v);
        }
        best=warp_minimum(best);
        if (lane==0) minima[threadIdx.x/32]=best;
        __syncthreads();
        prev=warp_minimum(lane<4 ? minima[lane] : EMPTY);
        __syncthreads();
        if (threadIdx.x==0) out[list*K+k]=prev;
    }
}
