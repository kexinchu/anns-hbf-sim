// Page-centric GPU read plan. Descriptors retain external ID and original result slot.
#include "../pages.cu"
#include <cuda_fp16.h>

namespace {
constexpr int address_bits=27, address_mask=(1<<address_bits)-1;
constexpr int tile=256;
constexpr int group_atomic=0, group_warp=1, group_sort=2, group_blocksort=3;
using Clock = unsigned long long;

__global__ void translate_rows(const int* ids,const int* map,int* descriptor,int* keys,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        int d=map[ids[i]];
        descriptor[i]=d;
        keys[i]=(d & address_mask)>>12;
    }
}

template<bool aggregate>
__global__ void build_lists(const int* ids,const int* map,int* descriptor,
                            int* head,int* next,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const int d=map[ids[i]], page=(d & address_mask)>>12;
    descriptor[i]=d;
    if constexpr(aggregate) {
        const unsigned peers=__match_any_sync(__activemask(),page);
        const int lane=threadIdx.x%32;
        int old=-1;
        const int first=__ffs(peers)-1;
        if(lane==first) old=atomicExch(head+page,i);
        old=__shfl_sync(peers,old,first);
        const unsigned later=peers & ((~1u)<<lane);
        next[i]=later ? i-lane+__ffs(later)-1 : old;
    } else {
        next[i]=atomicExch(head+page,i);
    }
}

// A CTA-local bitonic network for the fixed 32 x 64 batch.
__global__ void block_group(const int* ids,const int* map,int* descriptor,int* head,int* next) {
    __shared__ unsigned packed[2048];
    for(int i=threadIdx.x;i<2048;i+=blockDim.x) {
        const int d=map[ids[i]];
        descriptor[i]=d;
        packed[i]=(((d & address_mask)>>12)<<11) | i;
    }
    __syncthreads();
    for(int width=2;width<=2048;width*=2) {
        for(int stride=width/2;stride;stride/=2) {
            for(int i=threadIdx.x;i<2048;i+=blockDim.x) {
                const int other=i^stride;
                if(other>i) {
                    const unsigned a=packed[i], b=packed[other];
                    if((i&width) ? a<b : a>b) { packed[i]=b; packed[other]=a; }
                }
            }
            __syncthreads();
        }
    }
    for(int i=threadIdx.x;i<2048;i+=blockDim.x) {
        const unsigned page=packed[i]>>11, slot=packed[i]&2047;
        if(!i || (packed[i-1]>>11)!=page) head[page]=slot;
        next[slot]=i+1<2048 && (packed[i+1]>>11)==page ? int(packed[i+1]&2047) : -1;
    }
}

__global__ void sorted_lists(const int* keys,const int64_t* order,int* head,int* next,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    if(!i || keys[i-1]!=keys[i]) head[keys[i]]=int(order[i]);
    next[order[i]]=i+1<n && keys[i]==keys[i+1] ? int(order[i+1]) : -1;
}

// Deterministic compact runs; consecutive live pages, not empty page numbers,
// are distributed round-robin across workers. Each tile owns a fixed output slice.
__global__ void compact_pages(const int* head,int np,int* live,int* counts) {
    __shared__ int warp_sizes[tile/32];
    const int lane=threadIdx.x%32, w=threadIdx.x/32;
    const int p=blockIdx.x*tile+threadIdx.x;
    const bool valid=p<np && head[p]>=0;
    const unsigned mask=__ballot_sync(all,valid);
    if(!lane) warp_sizes[w]=__popc(mask);
    __syncthreads();
    int offset=0;
    for(int j=0;j<w;++j) offset+=warp_sizes[j];
    if(valid) live[blockIdx.x*tile+offset+__popc(mask & ((1u<<lane)-1))]=p;
    if(threadIdx.x==tile-1) counts[blockIdx.x]=offset+warp_sizes[w];
}

// Decode the four adjacent coordinates consumed by a lane together.
__device__ float4 components(const unsigned char* rec,int kind,int lane) {
    if(kind==0) return reinterpret_cast<const float4*>(rec)[lane];
    if(kind==1) {
        const __half2* halves=reinterpret_cast<const __half2*>(rec)+2*lane;
        const float2 lo=__half22float2(halves[0]), hi=__half22float2(halves[1]);
        return make_float4(lo.x,lo.y,hi.x,hi.y);
    }
    if(kind==2) {
        const uchar4 v=reinterpret_cast<const uchar4*>(rec)[lane];
        return make_float4(v.x,v.y,v.z,v.w);
    }
    const auto words=reinterpret_cast<const unsigned*>(rec);
    if(kind==3) {
        const int bit=28*lane, index=bit/32, shift=bit%32;
        const unsigned hi=shift>4 ? words[index+1] : 0;
        const unsigned v=__funnelshift_r(words[index],hi,shift);
        return make_float4(v&127u,(v>>7)&127u,(v>>14)&127u,(v>>21)&127u);
    }
    const int group=lane/8, shift=(lane%8)*4;
    const unsigned mask=words[group], flags=mask>>shift;
    int index=__popc(mask & ((1u<<shift)-1));
    for(int j=0;j<group;++j) index+=__popc(words[j]);
    const unsigned char* values=rec+16+index;
    const float a=(flags&1) ? *values++ : 0;
    const float b=(flags&2) ? *values++ : 0;
    const float c=(flags&4) ? *values++ : 0;
    const float d=(flags&8) ? *values : 0;
    return make_float4(a,b,c,d);
}

} // namespace

struct ReadPlan {
    const uint4* image;
    const float4* queries;
    const int *desc,*head,*next,*live,*counts,*pin_slot;
    const uint4* pinned;
    float* distances;
    int* fills;
    int *logpage;
    Clock *logtime,*end;
    int np, width, slots;
};

namespace {
template<bool record>
__device__ void consume(const ReadPlan& p, int page, uint4* frame, int& fills) {
    const int lane=threadIdx.x;
    int slot=p.head[page];
    if(slot<0) return;
    const int pin=p.pin_slot ? p.pin_slot[page] : -1;
    const uint4* data=frame;
    if(pin>=0) {
        data=p.pinned+pin*words_per_page;
    } else {
        if constexpr(record) {
            if(!lane) {
                const int i=blockIdx.x*p.slots+fills;
                p.logtime[i]=global_ns();
                p.logpage[i]=page;
            }
        }
        for(int w=lane;w<words_per_page;w+=warp) frame[w]=p.image[page*words_per_page+w];
        __syncwarp();
        ++fills;
    }
    for(;slot>=0;slot=p.next[slot]) {
        int d=p.desc[slot], k=d>>address_bits;
        auto rec=reinterpret_cast<const unsigned char*>(data)+(d & 4095);
        float4 q=p.queries[(slot/p.width)*warp+lane];
        const float4 x=components(rec,k,lane);
        float a=x.x-q.x, b=x.y-q.y, c=x.z-q.z, e=x.w-q.w;
        float score=a*a+b*b+c*c+e*e;
        for(int stride=16;stride;stride/=2) score+=__shfl_down_sync(all,score,stride);
        if(!lane) p.distances[slot]=score;
    }
    __syncwarp();
}

template<bool record>
__global__ void read_groups(ReadPlan p,bool compact) {
    __shared__ uint4 frame[words_per_page];
    int fills=0;
    if(compact) {
        int next=blockIdx.x;
        for(int block=0;block*tile<p.np;++block) {
            int count=p.counts[block];
            for(; next<count; next+=gridDim.x) consume<record>(p,p.live[block*tile+next],frame,fills);
            next-=count;
        }
    } else {
        for(int page=blockIdx.x;page<p.np;page+=gridDim.x) consume<record>(p,page,frame,fills);
    }
    if(!threadIdx.x) {
        p.fills[blockIdx.x]=fills;
        if constexpr(record) p.end[blockIdx.x]=global_ns();
    }
}
__global__ void timestamp(Clock* dst) { *dst=global_ns(); }
} // namespace

extern "C" int opt_stamp(cudaStream_t s, Clock* dst) {
    timestamp<<<1,1,0,s>>>(dst);
    return cudaGetLastError();
}
extern "C" int opt_plan(cudaStream_t s,int group,int n,int np,const int* ids,const int* map,
                        int* desc,int* keys,int* head,int* next) {
    auto err=cudaMemsetAsync(head,0xff,sizeof(int)*np,s);
    if(err!=cudaSuccess) return err;
    if(group==group_sort)
        translate_rows<<<(n+127)/128,128,0,s>>>(ids,map,desc,keys,n);
    else if(group==group_blocksort && n==2048)
        block_group<<<1,256,0,s>>>(ids,map,desc,head,next);
    else if(group==group_warp)
        build_lists<true><<<(n+127)/128,128,0,s>>>(ids,map,desc,head,next,n);
    else if(group==group_atomic)
        build_lists<false><<<(n+127)/128,128,0,s>>>(ids,map,desc,head,next,n);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
extern "C" int opt_finish(cudaStream_t s,int group,bool compact,int n,int np,const int* sorted,
                          const int64_t* order,int* head,int* next,int* live,int* counts) {
    if(group==group_sort)
        sorted_lists<<<(n+127)/128,128,0,s>>>(sorted,order,head,next,n);
    if(compact)
        compact_pages<<<(np+tile-1)/tile,tile,0,s>>>(head,np,live,counts);
    return cudaGetLastError();
}
extern "C" int opt_read(cudaStream_t s,ReadPlan p,bool compact,bool record,int workers,
                        const int* ids,int nq,int k,int* top) {
    if(record) read_groups<true><<<workers,warp,0,s>>>(p,compact);
    else read_groups<false><<<workers,warp,0,s>>>(p,compact);
    auto err=cudaGetLastError();
    if(err!=cudaSuccess) return err;
    topk_ids<<<nq,64,0,s>>>(ids,p.distances,p.width,k,top);
    return cudaGetLastError();
}
