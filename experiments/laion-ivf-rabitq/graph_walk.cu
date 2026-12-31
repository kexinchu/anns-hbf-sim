#include <math_constants.h>

constexpr int dimension = 512;
constexpr int degree = 64;
constexpr int width = 2;
constexpr int fanout = degree * width;
constexpr int beam = 256;
constexpr int slots = 8192;
constexpr int invalid = 0x7fffffff;
constexpr int expanded = 1 << 30;

__device__ int mark(int* seen, int id) {
    unsigned slot = (unsigned(id) * 2654435761u) >> 19;
    for (int i = 0; i < slots; ++i) {
        int old = atomicCAS(seen + slot, -1, id);
        if (old == -1) return id;
        if (old == id) return -1;
        slot = (slot + 1) & (slots - 1);
    }
    asm("trap;");
    return -1;
}

__device__ void frontier(const int* graph, int* seen, int* keys, int* next,
                         int iteration, int row) {
    __shared__ int parents[width];
    const int t = threadIdx.x;
    if (t == 0 && iteration > 0) {
        int count = 0;
        for (int i = 0; i < beam && count < width; ++i) {
            if (keys[i] < expanded) {
                parents[count++] = keys[i];
                keys[i] |= expanded;
            }
        }
        while (count < width) parents[count++] = -1;
    }
    __syncthreads();
    if (t < fanout) {
        int id = -1;
        if (iteration == 0) {
            // Deterministic starts shared by both graph arms.
            id = (t * 488009u + 586453u) % 1000000u;
        } else if (parents[t / degree] >= 0) {
            id = graph[parents[t / degree] * degree + t % degree];
        }
        next[t] = id < 0 ? -1 : mark(seen, id);
    }
    __syncthreads();
}

__device__ bool greater(float a, int x, float b, int y) {
    return a > b || (a == b && (x & (expanded - 1)) > (y & (expanded - 1)));
}

__device__ void merge(float* scores, int* keys, const float* fresh, const int* next) {
    const int t = threadIdx.x;
    if (t < beam) {
        scores[beam + t] = t < fanout && next[t] >= 0 ? fresh[t] : CUDART_INF_F;
        keys[beam + t] = t < fanout && next[t] >= 0 ? next[t] : invalid;
    }
    __syncthreads();
    // The existing beam is sorted ascending. Sort the incoming half descending.
    for (int step = 2; step <= beam; step *= 2) {
        for (int span = step / 2; span; span /= 2) {
            int i = beam + t, j = beam + (t ^ span);
            if (t < beam && j > i &&
                greater(scores[i], keys[i], scores[j], keys[j]) == ((t & step) != 0)) {
                float s = scores[i];
                int k = keys[i];
                scores[i] = scores[j];
                keys[i] = keys[j];
                scores[j] = s;
                keys[j] = k;
            }
            __syncthreads();
        }
    }
    for (int span = beam; span; span /= 2) {
        int j = t ^ span;
        if (j > t && greater(scores[t], keys[t], scores[j], keys[j])) {
            float s = scores[t];
            int k = keys[t];
            scores[t] = scores[j];
            keys[t] = keys[j];
            scores[j] = s;
            keys[j] = k;
        }
        __syncthreads();
    }
}

extern "C" __global__ void exact_frontier(const int* graph, int* visited, int* keys,
                                          int* next, int iteration) {
    int q = blockIdx.x;
    frontier(graph, visited + q * slots, keys + q * beam, next + q * fanout, iteration, q);
}

extern "C" __global__ void exact_merge(float* beam_scores, int* beam_keys, const float* fresh,
                                       const int* next) {
    __shared__ float scores[beam * 2];
    __shared__ int keys[beam * 2];
    int q = blockIdx.x, t = threadIdx.x;
    if (t < beam) {
        scores[t] = beam_scores[q * beam + t];
        keys[t] = beam_keys[q * beam + t];
    }
    __syncthreads();
    merge(scores, keys, fresh + q * fanout, next + q * fanout);
    if (t < beam) {
        beam_scores[q * beam + t] = scores[t];
        beam_keys[q * beam + t] = keys[t];
    }
}

extern "C" __global__ void compressed_walk(
    const int* graph, const unsigned* signs, const unsigned char* codes,
    const float2* factors, const unsigned short* lists, const float* rotated_queries,
    const float* center_dists, int* out, int iterations, int candidates) {
    __shared__ int seen[slots];
    __shared__ float scores[beam * 2], fresh[fanout], query[dimension];
    __shared__ int keys[beam * 2], next[fanout];
    int q = blockIdx.x, t = threadIdx.x;
    for (int i = t; i < slots; i += blockDim.x) seen[i] = -1;
    if (t < beam) { scores[t] = CUDART_INF_F; keys[t] = invalid; }
    query[t] = rotated_queries[q * dimension + t];
    __syncthreads();
    for (int iteration = 0; iteration < iterations; ++iteration) {
        frontier(graph, seen, keys, next, iteration, q);
        const int lane = t & 31, warp = t / 32;
        for (int j = warp; j < fanout; j += blockDim.x / 32) {
            int id = next[j];
            if (id < 0) continue;
            const auto* code = codes + id * 384;
            const auto* sign = signs + id * 16;
            float dot = 0;
            for (int d = lane; d < dimension; d += 32) {
                int bit = 6 * d, byte = bit / 8;
                unsigned packed = unsigned(code[byte]) << 8;
                if (bit % 8 > 2) packed |= code[byte + 1];
                unsigned magnitude = (packed >> (10 - bit % 8)) & 63;
                unsigned high = (sign[d / 32] >> (31 - lane)) & 1;
                dot = fmaf(query[d], float((high << 6) | magnitude) - 63.5f, dot);
            }
            for (int offset = 16; offset; offset /= 2)
                dot += __shfl_down_sync(0xffffffff, dot, offset);
            if (!lane) {
                float2 factor = factors[id];
                fresh[j] = factor.x + center_dists[q * 1024 + lists[id]] + factor.y * dot;
            }
        }
        __syncthreads();
        merge(scores, keys, fresh, next);
    }
    if (t < candidates) out[q * candidates + t] = keys[t] == invalid ? -1 : keys[t] & (expanded - 1);
}
