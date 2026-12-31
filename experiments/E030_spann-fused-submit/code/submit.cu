// One bit per physical row. Eight four-row pages fit in one bitmap word.
constexpr int ROW_WORDS = 30000000 / 32;
constexpr int ROW_THREADS = 256;
constexpr int ROW_BLOCKS = (ROW_WORDS + ROW_THREADS - 1) / ROW_THREADS;
static_assert(ROW_WORDS == 937500 && ROW_BLOCKS == 3663);

extern "C" __global__ void mark_physical_rows(const int4* meta, const int* pos, unsigned* bits) {
    const int4 list = meta[blockIdx.x];
    for (int row = threadIdx.x; row < list.y; row += blockDim.x) {
        const unsigned p = pos[list.w + row];
        atomicOr(bits + (p >> 5), 1u << (p & 31));
    }
}

__device__ __forceinline__ unsigned page_presence(unsigned rows) {
    rows |= rows >> 1;
    return (rows | (rows >> 2)) & 0x11111111u;
}

extern "C" __global__ void count_page_groups(const unsigned* bits, int* offsets) {
    __shared__ int warp_counts[8];
    const int word = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned rows = word < ROW_WORDS ? bits[word] : 0;
    int n = __popc(page_presence(rows));
    for (int d = 16; d; d >>= 1)
        n += __shfl_down_sync(0xffffffff, n, d);
    const int lane = threadIdx.x & 31;
    if (lane == 0) warp_counts[threadIdx.x >> 5] = n;
    __syncthreads();
    if (threadIdx.x == 0) {
        int count = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) count += warp_counts[i];
        offsets[blockIdx.x] = count;
    }
}

extern "C" __global__ void scan_page_groups(int* offsets, int capacity) {
    __shared__ int totals[32];
    // Four adjacent block counts per thread yield an ordered prefix for 3663 groups.
    const int first_group = threadIdx.x * 4;
    int count[4];
    int n = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        count[j] = first_group+j < ROW_BLOCKS ? offsets[first_group+j] : 0;
        n += count[j];
    }
    int offset = layout_exclusive(n, totals);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (first_group+j < ROW_BLOCKS) offsets[first_group+j] = offset;
        offset += count[j];
    }
    // A rejected submission has a negative count, emits no descriptors and
    // leaves destinations intact. Admitted batches use the original publish ABI.
    if (threadIdx.x == blockDim.x-1)
        offsets[ROW_BLOCKS] = offset <= capacity ? offset : -offset;
}

// The optional wire header defines encode_read for a different device endpoint.
#ifndef OCP_HBF_SQ
__device__ __forceinline__ int4 encode_read(int page,int first,int width,int slot,int epoch) {
    return make_int4((page<<5)|(first<<3)|width,slot,1,epoch);
}
#endif

extern "C" __global__ void emit_page_ranges(const unsigned* bits, const int* offsets,
        int* pages, int* slot, unsigned* masks, int4* sq, const int* epoch, int span) {
    if (offsets[ROW_BLOCKS] < 0) return;
    __shared__ int totals[32];
    const int word = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned rows = word < ROW_WORDS ? bits[word] : 0;
    unsigned active = page_presence(rows);
    int i = offsets[blockIdx.x] + layout_exclusive(__popc(active), totals);
    while (active) {
        const int shift = __ffs(active) - 1;
        const int page = word * 8 + (shift >> 2);
        const unsigned mask = (rows >> shift) & 15u;
        int4 command = make_int4(page,i,1,*epoch);
        if (span) {
            const int first = __ffs(mask) - 1;
            const int width = 32 - __clz(mask) - first;
            command = encode_read(page,first,width,i,*epoch);
            masks[i] = mask;
        }
        pages[i] = page;
        slot[page] = i;
        sq[i] = command;
        active &= active - 1;
        ++i;
    }
}

// Validation endpoint. Frozen keys and real corpus pages form a small backing
// store. Only writes bytes covered by a published descriptor into its sample slot.
extern "C" __global__ void check_landing(const int4* sq, const int4* bell, const int* slots,
        const int* keys, const uint4* backing, uint4* landed, int count, int span) {
    int k = blockIdx.x;
    int i = slots[k];
    if (k >= count || i < 0 || i >= bell->y) return;
    int4 d = sq[i];
    int page = span ? (d.x >> 5) : d.x;
    int first = span ? ((d.x >> 3) & 3) : 0;
    int width = span ? (d.x & 7) : 4;
    if (d.y != i || d.z != 1 || d.w != bell->x || keys[k] != page) return;
    for (int part = threadIdx.x; part < 256; part += blockDim.x) {
        int row = part >> 6;
        if (row >= first && row < first + width)
            landed[k * 256 + part] = backing[k * 256 + part];
    }
}
