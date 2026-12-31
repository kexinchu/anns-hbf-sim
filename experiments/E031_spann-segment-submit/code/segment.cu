// Appended after E030's kernels. Physical layout and SQ fields are unchanged.
__device__ __forceinline__ unsigned long long segment_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
extern "C" __global__ void clock_start(unsigned long long* stamp) {
    stamp[0] = segment_clock();
}
extern "C" __global__ void clock_end(unsigned long long* stamp, int index) {
    stamp[index] = segment_clock();
}
extern "C" __global__ void publish_whole_clock(const int* n, int4* bell,
        const int* epoch, unsigned long long* stamp) {
    // Same E021 publication body, followed by a single measurement store.
    __threadfence_system();
    *bell = make_int4(*epoch,*n,*n,0);
    __threadfence_system();
    stamp[1] = segment_clock();
}
extern "C" __global__ void locate_ranges(const int* offsets, int grain, int segments, int* bounds) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s > segments) return;
    int total = offsets[ROW_BLOCKS];
    if (total <= 0 || static_cast<long long>(s)*grain >= total) {
        bounds[s] = ROW_BLOCKS;
        return;
    }
    int target = s*grain, lo = 0, hi = ROW_BLOCKS;
    // Last group beginning at or before the target. Repeated offsets are empty groups.
    while (lo < hi) {
        int mid = (lo+hi+1)/2;
        if (offsets[mid] <= target) lo = mid;
        else hi = mid-1;
    }
    bounds[s] = lo;
}

template<bool Clipped>
__device__ __forceinline__ void write_word(unsigned rows, unsigned active, int word,
        int ordinal, int begin, int end, int epoch, int* pages, int* slot,
        unsigned* masks, int4* sq) {
    while (active) {
        int shift = __ffs(active)-1;
        if (!Clipped || (ordinal >= begin && ordinal < end)) {
            int page = word*8+(shift>>2);
            unsigned mask = (rows >> shift) & 15u;
            int first = __ffs(mask)-1;
            int width = 32-__clz(mask)-first;
            pages[ordinal] = page;
            slot[page] = ordinal;
            masks[ordinal] = mask;
            sq[ordinal] = encode_read(page,first,width,ordinal,epoch);
        }
        ++ordinal;
        active &= active-1;
    }
}
extern "C" __global__ void emit_segment(const unsigned* bits, const int* offsets,
        const int* bounds, int segment, int grain, int* pages, int* slot,
        unsigned* masks, int4* sq, const int* epoch) {
    int begin = segment * grain;
    int end = min(begin+grain, offsets[ROW_BLOCKS]);
    if (begin >= end) return;
    __shared__ int totals[32];
    int limit = min(ROW_BLOCKS,bounds[segment+1]+1);
    for (int group=bounds[segment]+blockIdx.x; group<limit; group+=gridDim.x) {
        int base=offsets[group], next=offsets[group+1];
        if (base >= end || next <= begin) continue;
        int word = group * blockDim.x + threadIdx.x;
        unsigned rows = word < ROW_WORDS ? bits[word] : 0;
        unsigned active = page_presence(rows);
        int ordinal = base + layout_exclusive(__popc(active),totals);
        if (begin <= base && next <= end)
            write_word<false>(rows,active,word,ordinal,begin,end,*epoch,pages,slot,masks,sq);
        else
            write_word<true>(rows,active,word,ordinal,begin,end,*epoch,pages,slot,masks,sq);
        __syncthreads(); // Before the next tile reuses the CTA's prefix storage.
    }
}

__device__ __forceinline__ void range_commit(int4* addr, int e, int end, int total) {
    addr->y = end; addr->z = total; addr->w = 0;
    __threadfence_system();
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(&addr->x), "r"(e) : "memory");
}
__device__ __forceinline__ int range_epoch(const int4* addr) {
    int value;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(value) : "l"(&addr->x) : "memory");
    return value;
}
extern "C" __global__ void publish_segment(const int* size, int4* ranges, int4* final_bell,
        const int* epoch, int ordinal, int grain, unsigned long long* stamp, int timed) {
    int n = *size, e = *epoch, begin = ordinal*grain;
    if (n <= 0) {
        if (ordinal == 0) range_commit(final_bell,e,n,n);
        return;
    }
    if (begin >= n) return; // Stale inactive tail tokens carry an older epoch.
    int end = min(begin+grain,n);
    range_commit(ranges+ordinal,e,end,n);
    if (end==n) range_commit(final_bell,e,n,n);
    __threadfence_system();
    if (timed) stamp[1+ordinal] = segment_clock();
}

// Shared utility for endpoint/CQ kernels. Read only the eligible SQ interval after
// acquiring the current epoch. Return [0,0) for empty, rejected, or stale ranges.
__device__ __forceinline__ int2 active_range(const int4* ranges, int s, int grain, int epoch) {
    const int4* r = ranges+s;
    if (range_epoch(r)!=epoch) return make_int2(0,0);
    int begin=s*grain, end=r->y, n=r->z;
    if (end<=begin || end>n || (grain>0 && end>begin+grain)) return make_int2(0,0);
    return make_int2(begin,end);
}
extern "C" __global__ void consume_range_sq(const int4* sq, const int4* ranges, int ordinal,
        int grain, const int* epoch, int2* cq) {
    __shared__ int2 interval;
    if (threadIdx.x==0) interval=active_range(ranges,ordinal,grain,*epoch);
    __syncthreads();
    int i=interval.x+blockIdx.x*blockDim.x+threadIdx.x;
    if (i<interval.y) {
        int4 d=sq[i];
        #ifdef OCP_HBF_SQ
        bool valid = hbf32::valid(d.x,d.z);
#else
        bool valid = d.x>=0 && d.z==1;
#endif
        cq[i]=make_int2(*epoch,(valid && d.y==i && d.w==*epoch) ? 1 : -1);
    }
}

// Off-clock witness placed after each publication and before the next emit.
extern "C" __global__ void prefix_witness(const int* ref, const unsigned char* masks,
        int n, int capacity, int grain, int s, int segments, const int4* ranges, const int* epoch,
        const int* pages, const int* slot, const unsigned* side, const int4* sq, int* errors) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int e=*epoch, begin=s*grain, end=grain?min(n,begin+grain):n;
    if (i==0) {
        int2 r=active_range(ranges,s,grain,e);
        bool active = begin<n;
        if ((active && (r.x!=begin || r.y!=end || ranges[s].z!=n)) ||
            (!active && (r.y || range_epoch(ranges+s)==e))) atomicAdd(errors+0,1);
        for (int q=s+1;q<segments;++q)
            if (range_epoch(ranges+q)==e) atomicAdd(errors+1,1);
    }
    if (i>=capacity) return;
    if (i>=end) {
        if (pages[i]!=-1 || side[i]!=0 || sq[i].w!=-1 ||
            (i<n && slot[ref[i]]!=-1)) atomicAdd(errors+2,1);
    } else if (i>=begin) {
        unsigned mask=masks[i];
        int first=__ffs(mask)-1, width=32-__clz(mask)-first;
        int4 d=sq[i];
        int4 expected = encode_read(ref[i],first,width,i,e);
        if (pages[i]!=ref[i] || slot[ref[i]]!=i || side[i]!=mask ||
            d.x!=expected.x || d.y!=i || d.z!=expected.z || d.w!=e)
            atomicAdd(errors+3,1);
    }
}
