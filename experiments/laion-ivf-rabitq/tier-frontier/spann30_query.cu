#include <cuda_fp16.h>

using Key = unsigned long long;
constexpr Key EMPTY = ~0ULL;
constexpr int TILE = 64;
constexpr int K = 10;

__device__ float sqdist(const half* x, const float* q) {
    float sum = 0.0f;
    for (int j=threadIdx.x % 32; j<512; j+=32) {
        float d = __half2float(x[j]) - q[j];
        sum = fmaf(d,d,sum);
    }
    for (int step=16; step; step/=2)
        sum += __shfl_down_sync(0xffffffff, sum, step);
    return sum;
}

__device__ Key key(float d, unsigned id) {
    return (Key(__float_as_uint(d))<<32) | id;
}

extern "C" __global__ void head_scores(const half* x, const float* q, const unsigned* order,
                                       int width, float* out) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, b=blockIdx.y;
    if (i>=width) return;
    float d=sqdist(x+size_t(order[b*width+i])*512,q+b*512);
    if(threadIdx.x%32==0) out[b*width+i]=d;
}

// One block handles 64 consecutive original vectors from a single requested list.
extern "C" __global__ void tile_top(const unsigned char* image, const float* q,
        const int4* list, const int* ends,int nlists,Key* result) {
    int t=threadIdx.x, tile=blockIdx.x;
    __shared__ int which;
    __shared__ Key scores[TILE];
    if(t==0) {
        int lo=0,hi=nlists;
        while(lo<hi){int mid=(lo+hi)/2; if(ends[mid]<=tile) lo=mid+1; else hi=mid;}
        which=lo;
    }
    __syncthreads();
    const int4 m=list[which]; // page slot, record count, query, candidate ordinal
    int begin=(tile-(which ? ends[which-1] : 0))*TILE;
    const unsigned char* base=image+size_t(m.x)*4096;
    for(int row=t/32;row<TILE;row+=blockDim.x/32) {
        if(begin+row<m.y) {
            const unsigned char* record=base+size_t(begin+row)*1028;
            float d=sqdist((const half*)(record+4),q+m.z*512);
            if(t%32==0) scores[row]=key(d,*(const unsigned*)record);
        } else if(t%32==0) scores[row]=EMPTY;
    }
    __syncthreads();
    for(int width=2;width<=TILE;width*=2)
        for(int stride=width/2;stride;stride/=2) {
            if(t<TILE){int j=t^stride;
                if(j>t && ((scores[t]>scores[j])==((t&width)==0))){
                    Key v=scores[t];scores[t]=scores[j];scores[j]=v;
                }
            }
            __syncthreads();
        }
    if(t<K) result[tile*K+t]=scores[t];
}

__device__ Key next_key(Key current, Key* scratch) {
    const int t=threadIdx.x;
    scratch[t]=current;
    __syncthreads();
    for(int stride=blockDim.x/2;stride;stride/=2){
        if(t<stride) scratch[t]=min(scratch[t],scratch[t+stride]);
        __syncthreads();
    }
    Key next=scratch[0];
    __syncthreads();
    return next;
}

extern "C" __global__ void list_top(const Key* candidates,const int* ends,Key* out) {
    __shared__ Key scratch[128];
    int list=blockIdx.x,t=threadIdx.x;
    int lo=(list ? ends[list-1] : 0)*K,hi=ends[list]*K;
    Key prev=EMPTY;
    for(int k=0;k<K;k++){
        Key best=EMPTY;
        for(int i=lo+t;i<hi;i+=blockDim.x){
            Key v=candidates[i];
            if(k==0 || v>prev) best=min(best,v);
        }
        prev=next_key(best,scratch);
        if(!t) out[list*K+k]=prev;
    }
}

extern "C" __global__ void batch_top(const Key* candidates,const int* lists_end,
                                    const Key* heads,int* out) {
    __shared__ Key scratch[128];
    int b=blockIdx.x,t=threadIdx.x;
    int lo=(b ? lists_end[b-1] : 0)*K,hi=lists_end[b]*K;
    Key prev=EMPTY;
    for(int k=0;k<K;k++) {
        Key best=EMPTY;
        if(t<K){Key v=heads[b*K+t]; if(k==0 || v>prev) best=v;}
        for(int i=lo+t;i<hi;i+=blockDim.x) {
            Key v=candidates[i];
            if(k==0 || v>prev) best=min(best,v);
        }
        prev=next_key(best,scratch);
        if(!t) out[b*K+k]=(int)prev;
    }
}
