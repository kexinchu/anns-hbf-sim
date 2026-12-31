// One immutable descriptor per needed 4 KiB page. A queue belongs to one CUDA stream.
using Key = unsigned long long;
constexpr unsigned lanes = 0xffffffffu;
constexpr Key empty_key = ~Key{0};
constexpr int slot_bits = 11;
constexpr int slot_mask = (1 << slot_bits) - 1;

__device__ Key select_key(Key a, Key b, int index, int width, int stride) {
    const bool take_min = ((index & width) == 0) == ((index & stride) == 0);
    return take_min ? min(a,b) : max(a,b);
}

template<class Id>
__device__ void plan(const Id* ids, int n, int capacity, int rows, int hot, int base,
                     int corpus, int epoch, int* slots, int4* descriptors,
                     int* bell, int* status) {
    __shared__ Key keys[2048];
    __shared__ int prefix[64];
    __shared__ int count;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    if (!tid) *status = 0;
    __syncthreads();
    for (int i=tid; i<capacity; i+=blockDim.x) {
        Key key = empty_key;
        if (i<n) {
            const auto id = ids[i];
            slots[i] = 0; // The decoder addresses resident rows by the original ID.
            if (id<0 || id>=corpus) atomicExch(status,1);
            else if (id>=hot) key = (Key(id/rows) << slot_bits) | i;
        }
        keys[i] = key;
    }
    __syncthreads();
    for (int width=2; width<=capacity; width*=2) {
        for (int stride=width/2; stride>=32; stride/=2) {
            for (int i=tid; i<capacity; i+=blockDim.x) {
                const int j = i^stride;
                if (i<j) {
                    const Key a=keys[i], b=keys[j];
                    keys[i]=select_key(a,b,i,width,stride);
                    keys[j]=select_key(a,b,j,width,stride);
                }
            }
            __syncthreads();
        }
        for (int i=tid; i<capacity; i+=blockDim.x) {
            Key key=keys[i];
            for (int stride=min(16,width/2); stride; stride/=2) {
                const Key other=__shfl_xor_sync(lanes,key,stride);
                key=select_key(key,other,i,width,stride);
            }
            keys[i]=key;
        }
        __syncthreads();
    }
    int local_rank[8];
    for (int i=tid; i<capacity; i+=blockDim.x) {
        const Key k=keys[i];
        const bool head=k!=empty_key && (i==0 || (keys[i-1]>>slot_bits)!=(k>>slot_bits));
        const unsigned mask=__ballot_sync(lanes,head);
        if (!lane) prefix[i/32]=__popc(mask);
        local_rank[i/blockDim.x]=__popc(mask & (lanes>>(31-lane))) - 1;
    }
    __syncthreads();
    if (!tid) {
        int total=0;
        for (int w=0; w<capacity/32; ++w) {
            const int heads=prefix[w];
            prefix[w]=total;
            total+=heads;
        }
        count=total;
    }
    __syncthreads();
    for (int i=tid; i<capacity; i+=blockDim.x) {
        const Key k=keys[i];
        if (k==empty_key) continue;
        const int page=int(k>>slot_bits), original=int(k & slot_mask);
        const int slot=prefix[i/32]+local_rank[i/blockDim.x];
        slots[original]=slot*rows+int(ids[original]%rows);
        if (i==0 || (keys[i-1]>>slot_bits)!=Key(page))
            descriptors[slot]=make_int4(base+page,slot,0,epoch);
    }
    __syncthreads();
    for (int i=tid; i<n; i+=blockDim.x) {
        const auto id=ids[i];
        if (id>=hot && id<corpus)
            atomicOr(&descriptors[slots[i]/rows].z,1<<int(id%rows));
    }
    __threadfence_system();
    __syncthreads();
    if (!tid) {
        bell[0]=*status ? 0 : count;
        __threadfence_system();
        atomicExch(bell+1,epoch);
    }
}

#define DEFINE_PLAN(name, type) \
extern "C" __global__ void name(const type* ids, int n, int cap, int rows, int hot, \
                                 int base, int corpus, int epoch, int* slots, int4* desc, \
                                 int* bell, int* status) { \
    plan(ids,n,cap,rows,hot,base,corpus,epoch,slots,desc,bell,status); \
}
DEFINE_PLAN(plan32, int)
DEFINE_PLAN(plan64, long long)

// Device endpoint proxy. Descriptors are the only input selecting payloads.
// The sorted backing keys may contain pages never issued by this queue.
extern "C" __global__ void serve(const int4* descriptors,const int* bell,int epoch,
                                 int limit,int rows,int span,const int* backing_ids,int backing_count,
                                 const uint4* backing,uint4* stage,int* completed,int* status) {
    const int i=blockIdx.x;
    if (bell[1]!=epoch || bell[0]<0 || bell[0]>limit) {
        if (!threadIdx.x) atomicExch(status,2);
        return;
    }
    if (i>=bell[0]) return;
    __shared__ int source, begin_word, end_word;
    if (!threadIdx.x) {
        const int4 d=descriptors[i];
        int lo=0,hi=backing_count;
        while (lo<hi) {
            const int mid=lo+(hi-lo)/2;
            if (backing_ids[mid]<d.x) lo=mid+1;
            else hi=mid;
        }
        const bool valid=d.y==i && d.w==epoch && d.z>0 && d.z<(1<<rows) &&
                         lo<backing_count && backing_ids[lo]==d.x;
        source=valid ? lo : -1;
        if (valid) {
            const int words_per_row=4096/(rows*sizeof(uint4));
            begin_word=span ? (__ffs(d.z)-1)*words_per_row : 0;
            end_word=span ? (32-__clz(d.z))*words_per_row : 4096/sizeof(uint4);
        }
        if (!valid) atomicExch(status,3);
    }
    __syncthreads();
    if (source<0) return;
    constexpr int words=4096/sizeof(uint4);
    for (int j=begin_word+threadIdx.x; j<end_word; j+=blockDim.x)
        stage[i*words+j]=backing[source*words+j];
    __syncthreads();
    if (!threadIdx.x) completed[i]=epoch;
}
