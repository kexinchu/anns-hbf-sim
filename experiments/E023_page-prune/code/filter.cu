// Staging fixture only. Input is a sequence of <int id,half[512]> records.
extern "C" __global__ void stage_chunk(const unsigned* input,const int4* plan,
        const int* unsorted_pos,const int* slot,unsigned* written,unsigned* buf){
    int lane=threadIdx.x&31;int4 m=plan[blockIdx.x];
    for(int r=threadIdx.x/32;r<m.y;r+=blockDim.x/32){
        int p=unsorted_pos[m.w+r],win=0;
        if(!lane)win=!(atomicOr(written+(p>>5),1u<<(p&31))&(1u<<(p&31)));
        if(!__shfl_sync(~0u,win,0))continue;
        const unsigned* src=input+m.x*1024+r*257+1;
        unsigned* dst=buf+(size_t(slot[p>>2])*4+(p&3))*256;
        for(int k=lane;k<256;k+=32)dst[k]=src[k];
    }
}
// A CTA uses 8 warps to project one query onto eight basis vectors.
extern "C" __global__ void project96(const float* q,const float* basis,float* result){
    int dim=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31,qi=blockIdx.y;
    float dot=0;
    #pragma unroll
    for(int d=lane;d<512;d+=32)dot=fmaf(q[qi*512+d],basis[dim*512+d],dot);
    for(int d=16;d;d/=2)dot+=__shfl_down_sync(~0u,dot,d);
    if(!lane)result[qi*96+dim]=dot;
}
// 14 uint32 words per original ID, unpacked in one thread. Subtract projected
// quantization error and guard, then divide by a bound on ||P||_2 squared.
__device__ __forceinline__ bool pca_live(const unsigned* row,const float* q,float tau){
    float scale=__uint_as_float(row[12]),err=__uint_as_float(row[13]),s=0;
    #pragma unroll
    for(int a=0;a<12;a++){
        unsigned v=row[a];
        #pragma unroll
        for(int b=0;b<8;b++){
            float delta=q[8*a+b]-scale*(int((v>>(4*b))&15)-8);
            s=fmaf(delta,delta,s);
        }
    }
    float lb=fmaxf(0.f,sqrtf(s)-err-0.0001f);
    return !(lb*lb>(tau+0.0001f)*1.0001f);
}
// All references must survive the *per-query* test before using a slot. A
// single remaining consumer is sufficient to keep the entire physical page.
// One CTA per list, stable prefix within that list, no cross-list dedup.
extern "C" __global__ void test_rows(const int4* original,const int4* part,
        const int* pos,const int* inverse,const int* slot,const half* radius,
        const float* query_head,const float* pq,const unsigned* codes,
        const Key* top,int pca,int slab,int4* live,int* packed,unsigned* masks){
    int t=threadIdx.x,l=blockIdx.x; int4 m=part[l];
    int query=m.z;
    __shared__ int sums[32],base;
    __shared__ float proj[96],pivot,tau;
    if(!t){
        base=0;
        tau=__uint_as_float(unsigned(top[query*K+K-1]>>32));
        if(!pca)pivot=sqrtf(query_head[original[l].x]);
    }
    if(pca && t<96)proj[t]=pq[query*96+t];
    __syncthreads();
    // The two lists in a slab pair have total length at most 4096.
    int dst=l*4096+(slab?4096-m.y:0);
    for(int a=0;a<m.y;a+=blockDim.x){
        int k=a+t,x=0,keep=0;
        if(k<m.y){
            x=pos[m.w+k];
            if(pca)keep=pca_live(codes+size_t(inverse[x])*14,proj,tau);
            else {
                float lb=fmaxf(0.f,fabsf(pivot-__half2float(radius[m.w+k]))-0.003f);
                keep=!(lb*lb>tau+0.0001f);
            }
            if(keep)atomicOr(masks+slot[x>>2],1u<<(x&3));
        }
        int end=layout_exclusive(keep,sums)+keep+base;
        if(keep)packed[dst+end-1]=x;
        __syncthreads();
        if(t==blockDim.x-1)base=end;
        __syncthreads();
    }
    if(!t)live[l]=make_int4(m.x,base,m.z,dst);
}
// Aggregate surviving slot counts per tile, scan in a single CTA. Tile-local
// order is restored in the second scatter. Slot IDs retain their original values.
extern "C" __global__ void tally_slots(const unsigned* mask,int* sums){
    __shared__ int shared[32];
    int t=threadIdx.x;
    unsigned vote=__ballot_sync(~0u,mask[blockIdx.x*512+t]!=0);
    if(!(t&31))shared[t>>5]=__popc(vote);
    __syncthreads();
    if(t<32){
        int n=t<16?shared[t]:0;
        for(int d=16;d;d/=2)n+=__shfl_down_sync(~0u,n,d);
        if(!t)sums[blockIdx.x]=n;
    }
}
extern "C" __global__ void slot_prefix(int* sums){
    __shared__ int scratch[32];
    int t=threadIdx.x,n=sums[t];
    int v=layout_exclusive(n,scratch);
    sums[t]=v;
    if(t==1023)sums[1024]=v+n;
}
extern "C" __global__ void emit_live(const int* pages,const unsigned* masks,
           const int* sums,int begin,int span,int4* sq){
    __shared__ int scratch[32];
    int i=blockIdx.x*512+threadIdx.x;
    unsigned m=masks[i];
    int offset=sums[blockIdx.x]+layout_exclusive(int(m!=0),scratch);
    if(m){
        int first=__ffs(m)-1,width=32-__clz(m)-first;
        int addr=span?(pages[i]<<5)|(first<<3)|width:pages[i];
        sq[offset]=make_int4(addr,begin+i,1,1);
    }
}
