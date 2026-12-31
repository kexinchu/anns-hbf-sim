// Stable rank for 35 CAGRA heads. Keep order on equal FP32 distances.
extern "C" __global__ void rank_heads(const unsigned* candidates, const float* d,
        const int* counts, const unsigned* head_ids, unsigned* rank, unsigned char* keep,
        Key* seed, int* epoch){
    int t=threadIdx.x,q=blockIdx.x,b=35*q;
    if(t==0 && !q)++*epoch;
    __shared__ float scores[35];
    __shared__ unsigned ids[35];
    if(t<35){
        unsigned id=candidates[b+t];
        float v=d[b+t];
        int j=0;
        #pragma unroll
        for(int k=0;k<35;++k){
            float other=d[b+k];
            j+=(other<v || (other==v && k<t));
        }
        scores[j]=v;ids[j]=id;
    }
    __syncthreads();
    if(t<35){
        unsigned h=ids[t];
        float cap=scores[0]*1.8f;
        rank[b+t]=h;
        keep[b+t]=(scores[t]<=cap || cap<=.1f) && counts[h]>0;
        if(t<10)seed[q*10+t]=key(scores[t],head_ids[h]);
    }
}
// Stable prefix across all queries produces the same list order and q-ends as NumPy.
extern "C" __global__ void pack_meta(const unsigned* rank,const unsigned char* keep,
       const int* counts,const int* off, int4* meta,int* qends){
    __shared__ int totals[32],base;
    if(threadIdx.x==0)base=0;
    __syncthreads();
    for(int a=0;a<2240;a+=blockDim.x){
        int i=a+threadIdx.x,used=(i<2240 && keep[i]);
        int j=layout_exclusive(used,totals)+base;
        if(used){
            unsigned h=rank[i];
            meta[j]=make_int4(0,counts[h],i/35,off[h]);
        }
        if(i<2240 && i%35==34)qends[i/35]=j+used;
        __syncthreads();
        if(threadIdx.x==blockDim.x-1)base=j+used;
        __syncthreads();
    }
    for(int i=base+threadIdx.x;i<2240;i+=blockDim.x)meta[i]=make_int4(0,0,0,0);
}
// x holds either the original page or a page with the starting lane and width.
// 7,500,000*32 fits in a signed int. y is the original slot and z is one CQ unit.
// The endpoint issues one contiguous range and writes into the same offsets.
extern "C" __global__ void submit_range(const int* pages,const int* n,const unsigned* mask,
        int4* sq, const int* epoch,int span){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<*n){
        unsigned bits=span?mask[i]:15;
        int first=__ffs(bits)-1;
        int width=32-__clz(bits)-first;
        int address=span ? (pages[i]<<5)|(first<<3)|width : pages[i];
        sq[i]=make_int4(address,i,1,*epoch);
    }
}
extern "C" __global__ void publish(const int* n,int4* bell,const int* epoch){
    __threadfence_system();
    *bell=make_int4(*epoch,*n,*n,0);
    __threadfence_system();
}
