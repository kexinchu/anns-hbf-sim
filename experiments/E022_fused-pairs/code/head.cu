// Supplemental list ownership. The static packed index contains position
// and up to two earlier one-based posting-list IDs. Index 0 is never active.
extern "C" __global__ void head_pages(const int4* meta,const Key* index,
        unsigned* bits,Key* heads) {
    const int4 m=meta[blockIdx.x];
    if(!threadIdx.x && m.y)atomicOr(heads+m.x,1ULL<<m.z);
    for(int r=threadIdx.x;r<m.y;r+=blockDim.x){
        unsigned page=(unsigned(index[m.w+r])&0x1ffffffu)>>2;
        atomicOr(bits+(page>>5),1u<<(page&31));
    }
}
// The lowest active list for a query wins. Physical layout and all requests
// remain unchanged. As with compact_pairs, each warp reserves a packed range.
extern "C" __global__ void head_pairs(const int4* meta,const Key* index,
        const int* slot,const Key* heads,int* packed_pos,int4* slab_meta,
        unsigned* mask,int span,int nlists){
    int l=blockIdx.x,t=threadIdx.x,lane=t&31;
    int4 m=meta[l];Key bit=1ULL<<m.z;
    __shared__ int count[2];
    if(t<2)count[t]=0;
    __syncthreads();
    for(int a=0;a<m.y;a+=blockDim.x){
        int r=a+t,p=-1,s=-1;
        bool win=false;
        if(r<m.y){
            Key v=index[m.w+r];
            p=int(v&0x1ffffffu);
            unsigned h1=(v>>25)&131071,h2=(v>>42)&131071;
            win=!((heads[h1]|heads[h2])&bit);
            if(win){
                s=slot[p>>2];
                if(span)atomicOr(mask+s,1u<<(p&3));
            }
        }
        unsigned low=__ballot_sync(~0u,win && s<SLAB);
        unsigned high=__ballot_sync(~0u,win && s>=SLAB);
        unsigned prior=(1u<<lane)-1;
        int left=0,right=0;
        if(!lane){
            if(low)left=atomicAdd(count,__popc(low));
            if(high)right=atomicAdd(count+1,__popc(high));
        }
        left=__shfl_sync(~0u,left,0);
        right=__shfl_sync(~0u,right,0);
        if(win){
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
