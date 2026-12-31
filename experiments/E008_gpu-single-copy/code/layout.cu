
// Appended to spann30_query.cu: reuse its squared distances, tie-breaking and Top-10.
constexpr int LAYOUT_WORDS = 7500000 / 32;
constexpr int LAYOUT_BLOCKS = (LAYOUT_WORDS + 255) / 256;
static_assert(LAYOUT_WORDS == 234375 && LAYOUT_BLOCKS == 916);

extern "C" __global__ void mark_pages(const int4* meta, const int* pos, unsigned* bits) {
    const int4 m = meta[blockIdx.x];
    for (int row = threadIdx.x; row < m.y; row += blockDim.x) {
        const unsigned page = unsigned(pos[m.w + row]) >> 2;
        atomicOr(bits + (page >> 5), 1u << (page & 31));
    }
}

__device__ __forceinline__ int layout_warp_sum(int value) {
    const unsigned lane = threadIdx.x & 31;
    for (int delta = 1; delta < 32; delta *= 2) {
        int other = __shfl_up_sync(0xffffffff, value, delta);
        if (lane >= delta) value += other;
    }
    return value;
}

// All lanes participate, including padding in the final bitmap block.
__device__ __forceinline__ int layout_exclusive(int value, int* totals) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int inclusive = layout_warp_sum(value);
    if (lane == 31) totals[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        int subtotal = lane < (blockDim.x >> 5) ? totals[lane] : 0;
        totals[lane] = layout_warp_sum(subtotal) - subtotal;
    }
    __syncthreads();
    return totals[warp] + inclusive - value;
}

extern "C" __global__ void count_words(const unsigned* bits, int* local, int* sums) {
    __shared__ int totals[32];
    const int word = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = word < LAYOUT_WORDS ? __popc(bits[word]) : 0;
    const int first = layout_exclusive(count, totals);
    if (word < LAYOUT_WORDS) local[word] = first;
    if (threadIdx.x == blockDim.x - 1) sums[blockIdx.x] = first + count;
}

extern "C" __global__ void scan_blocks(int* sums) {
    __shared__ int totals[32];
    const int i = threadIdx.x;
    const int count = i < LAYOUT_BLOCKS ? sums[i] : 0;
    const int first = layout_exclusive(count, totals);
    if (i <= LAYOUT_BLOCKS) sums[i] = first;
}

extern "C" __global__ void emit_pages(const unsigned* bits, const int* local,
                                      const int* sums, int* pages, int* slot) {
    const int word = blockIdx.x * blockDim.x + threadIdx.x;
    if (word >= LAYOUT_WORDS) return;
    unsigned pending = bits[word];
    int offset = sums[blockIdx.x] + local[word];
    while (pending) {
        const int page = word * 32 + __ffs(pending) - 1;
        pages[offset] = page;
        slot[page] = offset;
        ++offset;
        pending &= pending - 1;
    }
}

__device__ __forceinline__ size_t layout_byte_offset(int position, const int* slot) {
    return size_t(slot[position >> 2]) * 4096 + (position & 3) * 1024;
}

// Fixture only. A CAS winner copies all 512 FP16 values using its entire warp.
// Source records have a four-byte ID, so 32-bit copies are naturally aligned.
extern "C" __global__ void stage_payload(const unsigned char* image, const int4* meta,
        const int* pos, const int* slot, unsigned char* packed, int* written) {
    const int4 m = meta[blockIdx.x];
    const int lane = threadIdx.x & 31;
    for (int row = threadIdx.x / 32; row < m.y; row += blockDim.x / 32) {
        const int p = pos[m.w + row];
        int winner = 0;
        if (lane == 0) winner = atomicCAS(written + p, 0, 1) == 0;
        if (!__shfl_sync(0xffffffff, winner, 0)) continue;
        const unsigned char* record = image + size_t(m.x) * 4096 + size_t(row) * 1028;
        const unsigned* src = reinterpret_cast<const unsigned*>(record + 4);
        unsigned* dst = reinterpret_cast<unsigned*>(packed + layout_byte_offset(p, slot));
        for (int j = lane; j < 256; j += 32) dst[j] = src[j];
    }
}

extern "C" __global__ void indirect_top(const unsigned char* packed, const float* q,
        const int4* meta, const int* ends, int nlists, Key* result,
        const int* pos, const int* id_of_pos, const int* slot) {
    int t = threadIdx.x, tile = blockIdx.x;
    __shared__ int which;
    __shared__ Key scores[TILE];
    if (t == 0) {
        int lo = 0, hi = nlists;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (ends[mid] <= tile) lo = mid + 1;
            else hi = mid;
        }
        which = lo;
    }
    __syncthreads();
    const int4 m = meta[which];
    int begin = (tile - (which ? ends[which - 1] : 0)) * TILE;
    for (int row = t / 32; row < TILE; row += blockDim.x / 32) {
        if (begin + row < m.y) {
            int p = pos[m.w + begin + row];
            const half* vector = reinterpret_cast<const half*>(packed + layout_byte_offset(p, slot));
            float d = sqdist(vector, q + m.z * 512);
            if (t % 32 == 0) scores[row] = key(d, id_of_pos[p]);
        } else if (t % 32 == 0) {
            scores[row] = EMPTY;
        }
    }
    __syncthreads();
    for (int width = 2; width <= TILE; width *= 2) {
        for (int stride = width / 2; stride; stride /= 2) {
            if (t < TILE) {
                int j = t ^ stride;
                if (j > t && ((scores[t] > scores[j]) == ((t & width) == 0))) {
                    Key v = scores[t];
                    scores[t] = scores[j];
                    scores[j] = v;
                }
            }
            __syncthreads();
        }
    }
    if (t < K) result[tile * K + t] = scores[t];
}
