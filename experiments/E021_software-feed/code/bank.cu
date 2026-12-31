// Two 2 GiB HBM groups. Only permute the SQ; never change scatter destinations.
namespace {
constexpr int GROUP=524288, BANKS=20000, ROUNDS=64, WIDTH=512;
constexpr int TILES=(BANKS+WIDTH-1)/WIDTH, STRIDE=TILES*ROUNDS;
constexpr int OVERFLOW=2*BANKS;
static_assert(TILES==40 && STRIDE==5*WIDTH);

// Inclusive warp prefix. Called with a full warp, including padding lanes.
__device__ __forceinline__ int warp_prefix(int n) {
    const int lane=threadIdx.x&31;
    #pragma unroll
    for(int d=1;d<32;d*=2) {
        int a=__shfl_up_sync(0xffffffffu,n,d);
        if(lane>=d)n+=a;
    }
    return n;
}

__device__ __forceinline__ int exclusive(int n) {
    __shared__ int sums[WIDTH/32];
    int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    int p=warp_prefix(n);
    if(lane==31)sums[warp]=p;
    __syncthreads();
    if(warp==0) {
        int q=lane<WIDTH/32 ? sums[lane] : 0;
        q=warp_prefix(q)-q;
        if(lane<WIDTH/32)sums[lane]=q;
    }
    __syncthreads();
    return sums[warp]+p-n;
}
}

extern "C" __global__ void clear_counts(int* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<=OVERFLOW)counts[i]=0;
}

extern "C" __global__ void place_slots(const int* pages, const int* n, int* counts, int* slots) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=*n)return;
    int g=i/GROUP, bank=unsigned(pages[i])%BANKS;
    int r=atomicAdd(counts+g*BANKS+bank,1);
    if(r<ROUNDS)slots[(g*ROUNDS+r)*BANKS+bank]=i;
    else atomicExch(counts+OVERFLOW,1);
}

// A cell is valid iff rank < bank occupancy. Sparse holes are never read,
// so only the bank table and its overflow bit need to be cleared per batch.
extern "C" __global__ void count_tiles(const int* counts, int* sizes) {
    int g=blockIdx.x/STRIDE, rank=blockIdx.x/TILES%ROUNDS;
    int bank=blockIdx.x%TILES*WIDTH+threadIdx.x;
    int filled=bank<BANKS && rank<counts[g*BANKS+bank];
    int size=__syncthreads_count(filled);
    if(threadIdx.x==0)sizes[blockIdx.x]=size;
}

extern "C" __global__ void scan_tiles(int* sizes) {
    int i=blockIdx.x*STRIDE+threadIdx.x*5;
    int a[5],n=0;
    #pragma unroll
    for(int j=0;j<5;j++){a[j]=sizes[i+j];n+=a[j];}
    int offset=blockIdx.x*GROUP+exclusive(n);
    #pragma unroll
    for(int j=0;j<5;j++){sizes[i+j]=offset;offset+=a[j];}
}

extern "C" __global__ void pack_sq(const int4* src, const int* n, const int* counts,
        const int* slots, const int* offsets, int4* dst) {
    // Every block observes the same flag after the preceding kernel finishes.
    if(counts[OVERFLOW]) {
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i<*n)dst[i]=src[i];
        return;
    }
    int g=blockIdx.x/STRIDE, rank=blockIdx.x/TILES%ROUNDS;
    int bank=blockIdx.x%TILES*WIDTH+threadIdx.x;
    int filled=bank<BANKS && rank<counts[g*BANKS+bank];
    if(!__syncthreads_or(filled))return;
    int offset=offsets[blockIdx.x]+exclusive(filled);
    if(filled) {
        int slot=slots[(g*ROUNDS+rank)*BANKS+bank];
        dst[offset]=src[slot];
    }
}
