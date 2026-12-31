// A separate 4-bit sidecar per SQ entry (one uint32 allocated per page).
extern "C" __global__ void mask_rows(const int4* meta,const int* pos,const int* slot,unsigned* mask) {
    int4 m=meta[blockIdx.x];
    for(int i=threadIdx.x;i<m.y;i+=blockDim.x){
        unsigned p=pos[m.w+i];
        atomicOr(mask+slot[p>>2],1u<<(p&3));
    }
}
extern "C" __global__ void write_selected(uint4* dst,const unsigned* mask,unsigned seed){
    unsigned p=blockIdx.x, lane=threadIdx.x, i=p*256+lane;
    if(mask[p] & (1u<<(lane>>6))){
        unsigned v=(i^seed)*2654435761u;
        dst[i]=make_uint4(v,v^0xa500aa55u,~v,v*8191u);
    }
}
extern "C" __global__ void copy_selected(uint4* dst,const uint4* src,const unsigned* mask) {
    unsigned p=blockIdx.x,lane=threadIdx.x,i=p*256+lane;
    if(mask[p] & (1u<<(lane>>6))) dst[i]=src[i];
}
