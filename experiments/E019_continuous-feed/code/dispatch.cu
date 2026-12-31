// Completion records map physical page ID to its actual slot in the pool.
// A fresh epoch never needs a full bitmap reset between launches.
extern "C" __global__ void stamp(const int2* cq, int n, int epoch, int* mark, int* slot) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t<n){
        int2 x=cq[t];
        slot[x.x]=x.y; mark[x.x]=epoch;
    }
}
// Separate lists cannot be truncated together. Compact each list stably,
// keeping duplicate logical owners of a physical page until distinct-key Top-K.
extern "C" __global__ void compact_ready(const int4* metadata, const int* ends,
        const int* pos, const int* mark, int epoch, int* packed_pos, int4* out) {
    int h=blockIdx.x,t=threadIdx.x,base=h?ends[h-1]:0;
    int4 m=metadata[h];
    __shared__ int tmp[32],used;
    if(!t)used=0;
    __syncthreads();
    for(int a=0;a<m.y;a+=blockDim.x){
        int p=(a+t<m.y)?pos[m.w+a+t]:-1;
        int take=(p>=0 && mark[p>>2]==epoch);
        int j=layout_exclusive(take,tmp)+used;
        if(take)packed_pos[base+j]=p;
        __syncthreads();
        if(t==blockDim.x-1)used=j+take;
        __syncthreads();
    }
    if(!t)out[h]=make_int4(0,used,m.z,base);
}
extern "C" __global__ void tile_scan(int4 *meta, int lists, int* ends, int* total){
    __shared__ int tmp[32],used;
    int t=threadIdx.x;
    if(!t)used=0;
    __syncthreads();
    for(int a=0;a<lists;a+=blockDim.x){
        int h=a+t;
        int n=(h<lists)?(meta[h].y+TILE-1)/TILE:0;
        int v=layout_exclusive(n,tmp)+used+n;
        if(h<lists)ends[h]=v;
        __syncthreads();
        if(t==blockDim.x-1)used=v;
        __syncthreads();
    }
    if(!t)*total=used;
}
