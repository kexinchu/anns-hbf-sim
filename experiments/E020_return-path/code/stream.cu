// This is a functional SM consumer, not a hardware port. The throughput
// proxy switches just the FP16 read to a 1 MiB working set.
extern "C" __global__ void mark_owners(const int4* meta,const int* pos,const int* slot, Key* owners) {
    int4 m=meta[blockIdx.x];
    for(int j=threadIdx.x;j<m.y;j+=blockDim.x){
        int p=pos[m.w+j];
        atomicOr(owners+4*slot[p>>2]+(p&3),1ull<<m.z);
    }
}
extern "C" __global__ void make_mask(int n,const Key* owners,unsigned* bits) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p<n){
        unsigned m=0;
        for(int k=0;k<4;k++)m|=unsigned(owners[p*4+k]!=0)<<k;
        bits[p]=m;
    }
}
// Test fixture only. Fill every omitted row with NaNs.
extern "C" __global__ void poison(uint4* data,const unsigned* mask) {
    int p=blockIdx.x,t=threadIdx.x;
    if(!(mask[p]&(1u<<(t>>6))))data[p*256+t]=make_uint4(~0u,~0u,~0u,~0u);
}
extern "C" __global__ void direct(const unsigned char* data, const int* cq, const int* pages,
        const Key* owners,const int* ids,const float* query,int n,int shards,Key* top){
    int k=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(k>=4*n)return;
    int p=cq[k>>2],row=4*p+(k&3);
    Key todo=owners[row];
    if(!todo)return;
    int lane=threadIdx.x&31;
    unsigned id=ids[4*pages[p]+(k&3)];
    const half* x=reinterpret_cast<const half*>(data+size_t(row)*1024);
    float input[16];
    #pragma unroll
    for(int j=0;j<16;j++)input[j]=__half2float(x[lane+32*j]);
    // Shard by physical slot. A query-ID pair enters exactly once.
    int shard=(row^(row>>11))&(shards-1);
    while(todo){
        int b=__ffsll(todo)-1;
        todo&=todo-1;
        float d=0;
        #pragma unroll
        for(int j=0;j<16;j++){
            float delta=input[j]-query[b*512+lane+32*j];
            d=fmaf(delta,delta,d);
        }
        for(int j=16;j;j>>=1)d+=__shfl_down_sync(0xffffffff,d,j);
        if(lane==0){
            Key v=key(d,id);
            Key* dst=top+(b*shards+shard)*K;
            // Atomic kth cutoff decreases monotonically. On each compare-and-
            // insert the losing entry continues to the next rank.
            if(v<atomicAdd(dst+K-1,0ull)){
                for(int j=0;j<K && v!=EMPTY;j++)v=max(v,atomicMin(dst+j,v));
            }
        }
    }
}
extern "C" __global__ void finish(const Key* parts,const Key* seed,int shards,int* output){
    __shared__ Key temp[128];
    int b=blockIdx.x,t=threadIdx.x;
    Key last=EMPTY;
    for(int j=0;j<K;j++){
        Key v=t<K?seed[b*K+t]:EMPTY;
        if(j && v<=last)v=EMPTY;
        for(int i=t;i<shards*K;i+=blockDim.x){
            Key x=parts[b*shards*K+i];
            if(!j || x>last)v=min(v,x);
        }
        last=next_key(v,temp);
        if(!t)output[b*K+j]=int(last);
    }
}
