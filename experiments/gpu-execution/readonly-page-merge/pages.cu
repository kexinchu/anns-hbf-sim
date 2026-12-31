#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int warp = 32;
constexpr int rows_per_page = 8;
constexpr int words_per_page = 4096 / sizeof(float4);
constexpr unsigned all = 0xffffffffu;
struct FillTrace {
    int* pages;
    unsigned long long* times;
    unsigned long long* ends;
};

__device__ unsigned long long global_ns() {
    unsigned long long time;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time) :: "memory");
    return time;
}

// One warp owns each direct-mapped set for the batch. Its frame and tag are
// shared by all queries. A fill finishes before the next lookup in that set.
template<bool grouped, bool trace_fills = false>
__global__ void read_score(const float4* image, const float4* queries, const int* rows,
                           const int* keys, const int64_t* order, int slots, int width,
                           float* distances, int* requests, int* lookups, FillTrace trace = {}) {
    __shared__ float4 frame[words_per_page];
    const int lane = threadIdx.x;
    const int set = blockIdx.x;
    int tag = -1, fills = 0, probes = 0;
    for (int start = 0; start < slots; start += warp) {
        const int i = start + lane;
        const int key = i < slots ? keys[i] : -1;
        bool head = i < slots && (key & (gridDim.x - 1)) == set;
        if (grouped && head && i > 0) head = keys[i - 1] != key;
        unsigned todo = __ballot_sync(all, head);
        while (todo) {
            const int leader = __ffs(todo) - 1;
            const int page = __shfl_sync(all, key, leader);
            ++probes;
            if (tag != page) {
                if constexpr (trace_fills) {
                    if (lane == 0) {
                        trace.times[set * slots + fills] = global_ns();
                        trace.pages[set * slots + fills] = page;
                    }
                }
                for (int w = lane; w < words_per_page; w += warp)
                    frame[w] = image[static_cast<size_t>(page) * words_per_page + w];
                __syncwarp();
                tag = page;
                ++fills;
            }
            int j = start + leader;
            do {
                const int slot = grouped ? static_cast<int>(order[j]) : j;
                const int row = rows[slot] % rows_per_page;
                const float4 x = frame[row * warp + lane];
                const float4 q = queries[(slot / width) * warp + lane];
                const float a = x.x-q.x, b = x.y-q.y, c = x.z-q.z, d = x.w-q.w;
                float dist = a*a + b*b + c*c + d*d;
                for (int stride = warp / 2; stride; stride /= 2)
                    dist += __shfl_down_sync(all, dist, stride);
                if (lane == 0) distances[slot] = dist;
                ++j;
            } while (grouped && j < slots && keys[j] == page);
            __syncwarp();  // all consumers have read the frame before its reuse
            todo &= todo - 1;
        }
    }
    if (lane == 0) {
        if constexpr (trace_fills) trace.ends[set] = global_ns();
        requests[set] = fills;
        lookups[set] = probes;
    }
}

// At most 64 unique candidates/query. Preserve the original slots and break
// distance ties by vector ID, independently of the order of I/O completions.
__global__ void topk_ids(const int* ids, const float* distances, int width, int k, int* out) {
    __shared__ float d[64];
    __shared__ int v[64];
    const int i = threadIdx.x;
    const int start = blockIdx.x * width;
    if (i < width) {
        d[i] = distances[start+i];
        v[i] = ids[start+i];
    }
    __syncthreads();
    if (i >= width) return;
    int rank = 0;
    for (int j = 0; j < width; ++j)
        rank += d[j] < d[i] || (d[j] == d[i] && v[j] < v[i]);
    if (rank < k) out[blockIdx.x*k + rank] = v[i];
}
} // namespace

extern "C" int mapped_pointer(void* host, void** device) {
    return cudaHostGetDevicePointer(device, host, 0);
}

extern "C" int run_pages(cudaStream_t stream, const float4* image, const float4* queries,
                         const int* ids, const int* rows, const int* keys, const int64_t* order, int nq,
                         int width, int sets, int k, bool grouped, float* distances,
                         int* requests, int* lookups, int* top) {
    if (grouped)
        read_score<true><<<sets, warp, 0, stream>>>(image, queries, rows, keys, order,
            nq*width, width, distances, requests, lookups);
    else
        read_score<false><<<sets, warp, 0, stream>>>(image, queries, rows, keys, order,
            nq*width, width, distances, requests, lookups);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    topk_ids<<<nq, 64, 0, stream>>>(ids, distances, width, k, top);
    return cudaGetLastError();
}
