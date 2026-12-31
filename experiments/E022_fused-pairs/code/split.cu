// Metadata-only control. Both segments are known and cover the entire sorted
// posting list. One lower_bound per active list, no row ownership or dedup.
extern "C" __global__ void split_lists(const int4* meta,const int* pos,
        const int* pages,int lists,int4* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=lists)return;
    int4 m=meta[i];
    int mid=locate(pos,m.w,m.y,pages[SLAB]);
    out[i]=make_int4(0,mid,m.z,m.w);
    out[lists+i]=make_int4(SLAB,m.y-mid,m.z,m.w+mid);
}
