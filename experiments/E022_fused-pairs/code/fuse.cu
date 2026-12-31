// Each physical row has one bit for each query in the batch. One CTA owns a
// posting list. Two compact queues grow from opposite ends of the list's
// 4096-entry workspace, one for each HBM slab. No global sort or host merge.
constexpr int SLAB = 524288;
constexpr int STRIDE = 4096;
extern "C" __global__ void compact_pairs(const int4* meta, const int* pos,
        const int* slot, Key* owners, int* packed_pos, int4* slab_meta,
        int retain, int nlists) {
    const int l=blockIdx.x, t=threadIdx.x, lane=t&31;
    const int4 m=meta[l];
    const Key bit=1ULL<<m.z;
    __shared__ int count[2];
    if(t<2)count[t]=0;
    __syncthreads();
    // Atomic return selects exactly one winner for each (query,position).
    for(int base=0;base<m.y;base+=blockDim.x){
        int r=base+t,p=-1,s=-1;
        bool winner=false;
        if(r<m.y){
            p=pos[m.w+r];
            s=slot[p>>2];
            Key prev=atomicOr(owners+4*s+(p&3),bit);
            winner=retain || !(prev&bit);
        }
        unsigned low=__ballot_sync(~0u,winner && s<SLAB);
        unsigned high=__ballot_sync(~0u,winner && s>=SLAB);
        unsigned prior=(1u<<lane)-1;
        int left=0,right=0;
        if(!lane){
            if(low)left=atomicAdd(count,__popc(low));
            if(high)right=atomicAdd(count+1,__popc(high));
        }
        left=__shfl_sync(~0u,left,0);
        right=__shfl_sync(~0u,right,0);
        if(winner){
            int dst=s<SLAB ? left+__popc(low&prior) : STRIDE-1-right-__popc(high&prior);
            packed_pos[l*STRIDE+dst]=p;
        }
    }
    __syncthreads();
    if(!t){
        slab_meta[l]=make_int4(0,count[0],m.z,l*STRIDE);
        slab_meta[l+nlists]=make_int4(SLAB,count[1],m.z,(l+1)*STRIDE-count[1]);
    }
}
// Fold the mask lookup into descriptor generation. No mask_rows pass.
extern "C" __global__ void submit_owners(const int* pages,const int* n,const Key* owners,
        int4* sq,const int* epoch,int span) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<*n){
        int a=pages[i];
        if(span){
            unsigned bits=0;
            #pragma unroll
            for(int j=0;j<4;j++)bits|=unsigned(owners[4*i+j]!=0)<<j;
            int first=__ffs(bits)-1;
            a=(a<<5)|(first<<3)|(32-__clz(bits)-first);
        }
        sq[i]=make_int4(a,i,1,*epoch);
    }
}
// The original preparation launches one CTA per segment and fetches both
// lengths. Keep that contract. Counts are already known after compaction.
extern "C" __global__ void compact_ends(const int4* meta,int lists,int* ends,int* totals){
    int s=blockIdx.x,t=threadIdx.x;
    __shared__ int scratch[32],offset;
    if(t==0)offset=0;
    __syncthreads();
    for(int x=0;x<lists;x+=blockDim.x){
        int i=x+t;
        int n=i<lists?(meta[s*lists+i].y+TILE-1)/TILE:0;
        int v=layout_exclusive(n,scratch)+n+offset;
        if(i<lists)ends[s*lists+i]=v;
        __syncthreads();
        if(t==blockDim.x-1)offset=v;
        __syncthreads();
    }
    if(!t)totals[s]=offset;
}
