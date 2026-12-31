// Appended to E008 layout.cu and the original SPANN distance functions.
// Each posting list has its own segment. Do not truncate duplicated IDs from
// different lists together before reduction to ten distinct keys.
__device__ int locate(const int *pos, int start, int n, int page) {
    int l=0,r=n;
    while(l<r) {
        int mid=(l+r)>>1;
        if ((pos[start+mid]>>2)<page) l=mid+1; else r=mid;
    }
    return l;
}
extern "C" __global__ void segment_meta(const int4 *meta, int lists, const int *sorted,
    const int *pages, int size, int capacity, int4 *out, int *tile_ends, int *totals) {
    int s=blockIdx.x,t=threadIdx.x;
    int begin=pages[s*capacity], end=(s+1)*capacity<size ? pages[(s+1)*capacity] : 7500000;
    __shared__ int scratch[32],offset;
    if(t==0) offset=0;
    __syncthreads();
    for(int x=0;x<lists;x+=blockDim.x) {
        int i=x+t,n=0;
        if(i<lists){
            const int4 m=meta[i];
            int l=locate(sorted,m.w,m.y,begin);
            int r=locate(sorted,m.w,m.y,end);
            out[s*lists+i]=make_int4(s*capacity,r-l,m.z,m.w+l);
            n=(r-l+TILE-1)/TILE;
        }
        int v=layout_exclusive(n,scratch)+n+offset;
        if(i<lists)tile_ends[s*lists+i]=v;
        __syncthreads();
        if(t==blockDim.x-1) offset=v;
        __syncthreads();
    }
    if(t==0)totals[s]=offset;
}
extern "C" __global__ void update_top(const Key *candidates, const int *ends,
                                      const Key *running, Key *out) {
    __shared__ Key scratch[128];
    int q=blockIdx.x,t=threadIdx.x;
    int a=(q?ends[q-1]:0)*K,z=ends[q]*K;
    Key last=EMPTY;
    const Key carry=t<K?running[q*K+t]:EMPTY;
    for(int k=0;k<K;k++){
        Key v=(!k || carry>last)?carry:EMPTY;
        for(int j=a+t;j<z;j+=blockDim.x){
            Key x=candidates[j];
            if(!k || x>last)v=min(v,x);
        }
        last=next_key(v,scratch);
        if(!t)out[q*K+k]=last;
    }
}
// One stream-ordered credit release per slab. Receiver control is modeled.
extern "C" __global__ void release_slot(int *done,int epoch) {
    if(!threadIdx.x) {
        __threadfence_system();
        *done=epoch;
        __threadfence_system();
    }
}
