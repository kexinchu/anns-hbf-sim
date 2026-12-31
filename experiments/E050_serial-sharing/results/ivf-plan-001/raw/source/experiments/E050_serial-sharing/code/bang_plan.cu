// One GPU block consumes only a single row of parent IDs. A block's rolling
// directory belongs to the current batch and is reset before the first row.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
using u32 = unsigned;
using u64 = unsigned long long;
struct Entry { u32 key, slot; };
constexpr u32 F = ~0u;
__device__ __forceinline__ u32 mix(u32 x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15;
    x *= 0x846ca68bU; return x ^ (x >> 16);
}

// Return a deterministic page order in the sharing case, matching E049.
// Warp-local exchanges use registers. Only cross-warp stages touch shared memory.
__device__ __forceinline__ u64 ordered(u64 key,u64* buf) {
    const u32 i=threadIdx.x;
    for (u32 k=2;k<=blockDim.x;k*=2) {
        for (u32 j=k>>1;j;j>>=1) {
            u64 other;
            if (j<32) other=__shfl_xor_sync(F,key,j);
            else {
                buf[i]=key;
                __syncthreads();
                other=buf[i^j];
                __syncthreads();
            }
            bool low=(!(i&j))==(!(i&k));
            key=(low==(key<other))?key:other;
        }
    }
    return key;
}

template<bool share>
__global__ __launch_bounds__(1024,1) void plan(
    const int* parents,u32 width,Entry* table,u32 mask,
    u32* next,u32* output,u32* owner,u32* num) {
    __shared__ u64 keys[1024];
    __shared__ u32 scan[32];
    const u32 t=threadIdx.x, warp=t>>5, lane=t&31;
    const int input=t<width?parents[t]:-1;
    const u32 node=static_cast<u32>(input);
    u64 key=(u64(node)<<10)|t;
    if constexpr(share) {
        key=ordered(key,keys);
        keys[t]=key;
        __syncthreads();
    }
    const u32 q=key&1023, id=key>>10, page=id/3;
    const bool active=id!=F;
    const bool leader=active && (!share || !t || page!=u32(keys[t-1]>>10)/3);
    const u32 tag=page+1;
    // Private hash slices avoid both shared-page matches and shared-slot reuse in L0.
    if constexpr(!share) { if (active) table+=256*q; mask=255; }
    u32 ix=mix(page)&mask;
    bool fresh=false;
    if (leader) {
        while (true) {
            u32 prev;
            if constexpr(share) prev=atomicCAS(&table[ix].key,0u,tag);
            else {
                prev=table[ix].key;
                if (!prev) table[ix].key=tag;
            }
            if (!prev || prev==tag) {fresh=!prev;break;}
            ix=(ix+1)&mask;
        }
    }
    u32 votes=__ballot_sync(F,fresh);
    u32 rank=__popc(votes&((1u<<lane)-1u));
    if (!lane) scan[warp]=__popc(votes);
    __syncthreads();
    if (!warp) {
        u32 amount=lane<(blockDim.x>>5)?scan[lane]:0;
        u32 prefix=amount;
        #pragma unroll
        for (int step=1;step<32;step*=2) {
            u32 extra=__shfl_up_sync(F,prefix,step);
            if (lane>=step) prefix+=extra;
        }
        scan[lane]=prefix-amount;
        if (lane==31) *num=prefix;
    }
    __syncthreads();
    rank+=scan[warp];
    u32 base=*next;
    __syncthreads();
    if (fresh) {
        table[ix].slot=base+rank;
        output[rank]=page;
    }
    if (!t) *next=base+*num;
    __syncthreads();
    if (active) {
        // Every duplicate gets the same landing slot as its leader, including
        // a page first loaded at an earlier search step of the same batch.
        if (!leader) while(table[ix].key!=tag) ix=(ix+1)&mask;
        owner[q]=3*table[ix].slot+(id%3);
    }
}

#define CK(expr) do {cudaError_t err=(expr); if(err!=cudaSuccess){ \
 std::fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(err));return int(err);}}while(0)
extern "C" int measure(int B,int nb,int iters,int share,
    const int* width,const int* edges,const int* parents,u32* pages,u32* own,u32* counts,
    double* times,double* wall,double* event_total,u64* local_bytes) {
    using clock=std::chrono::steady_clock;
    const int nr=edges[nb];
    u32 maxwidth=32;
    while(maxwidth<u32(B)) maxwidth*=2;
    u32 capacity=share?maxwidth*256:B*256;
    const size_t matrix=size_t(nr)*B*4, space=capacity*sizeof(Entry)+4;
    *local_bytes=space+matrix*3+size_t(nr)*4;
    int* ids;u32 *output,*owner,*num,*next;Entry *table;
    CK(cudaMalloc(&ids,matrix));CK(cudaMalloc(&owner,matrix));CK(cudaMalloc(&output,matrix));
    CK(cudaMalloc(&table,space));CK(cudaMalloc(&num,size_t(nr)*4));
    next=(u32*)(table+capacity);
    CK(cudaMemcpy(ids,parents,matrix,cudaMemcpyHostToDevice));
    CK(cudaMemset(owner,0xff,matrix));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    std::vector<cudaEvent_t> stamp(nb+1);
    for (auto& x:stamp) {CK(cudaEventCreate(&x));}
    CK(cudaDeviceSynchronize());
    // Alternate orders between paired repetitions. Stream order is serial.
    // The second mode adds an explicit host fence after each kernel.
    for(int it=-1;it<iters;++it) for(int k=0;k<2;++k) {
        int fence=k^(it&1);
        auto start=clock::now();
        CK(cudaEventRecord(stamp[0],st));
        for(int i=0;i<nb;++i) {
            int threads=32;
            while(threads<width[i]) threads*=2;
            CK(cudaMemsetAsync(table,0,space,st));
            for(int j=edges[i];j<edges[i+1];++j){
                u32 off=j*B;
                if(share) plan<true><<<1,threads,0,st>>>(ids+off,width[i],table,capacity-1,next,output+off,owner+off,num+j);
                else plan<false><<<1,threads,0,st>>>(ids+off,width[i],table,capacity-1,next,output+off,owner+off,num+j);
                if(fence) {CK(cudaStreamSynchronize(st));}
            }
            CK(cudaEventRecord(stamp[i+1],st));
        }
        CK(cudaPeekAtLastError());
        CK(cudaStreamSynchronize(st));
        auto end=clock::now();
        if(it<0) continue;
        int row=it*2+fence;
        wall[row]=std::chrono::duration<double,std::micro>(end-start).count();
        float ms=0.; CK(cudaEventElapsedTime(&ms,stamp.front(),stamp.back()));
        event_total[row]=ms*1000.;
        for(int i=0;i<nb;++i) {
            CK(cudaEventElapsedTime(&ms,stamp[i],stamp[i+1]));
            times[row*nb+i]=ms*1000.;
        }
    }
    CK(cudaMemcpy(pages,output,matrix,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(own,owner,matrix,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(counts,num,size_t(nr)*4,cudaMemcpyDeviceToHost));
    for(auto x:stamp){CK(cudaEventDestroy(x));}
    CK(cudaStreamDestroy(st));CK(cudaFree(ids));CK(cudaFree(output));CK(cudaFree(owner));
    CK(cudaFree(num));CK(cudaFree(table));
    return 0;
}
