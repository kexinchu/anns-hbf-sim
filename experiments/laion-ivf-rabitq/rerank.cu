extern "C" __global__ void candidate_l2(const float* base, const float* queries,
                                       const long long* ids, float* scores,
                                       int candidates, int rows) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int query = blockIdx.y;
    if (warp >= candidates) return;
    int i = query * candidates + warp;
    auto id = ids[i];
    float sum = 0;
    if (id >= 0 && id < rows) {
        for (int d = lane; d < 512; d += 32) {
            float delta = base[id * 512 + d] - queries[query * 512 + d];
            sum = fmaf(delta, delta, sum);
        }
        for (int offset = 16; offset; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
    } else {
        sum = __int_as_float(0x7f800000);
    }
    if (!lane) scores[i] = sum;
}

extern "C" __global__ void candidate_top10(const long long* ids, const float* scores,
                                          long long* out, int candidates) {
    __shared__ float values[256];
    __shared__ long long keys[256];
    unsigned i = threadIdx.x;
    const int start = blockIdx.x * candidates;
    values[i] = scores[start + i];
    keys[i] = ids[start + i];
    __syncthreads();
    for (unsigned block = 2; block <= candidates; block *= 2) {
        for (unsigned span = block / 2; span; span /= 2) {
            unsigned j = i ^ span;
            if (j > i) {
                bool greater = values[i] > values[j] ||
                               (values[i] == values[j] && keys[i] > keys[j]);
                if (greater == ((i & block) == 0)) {
                    float v = values[i];
                    values[i] = values[j];
                    values[j] = v;
                    auto k = keys[i];
                    keys[i] = keys[j];
                    keys[j] = k;
                }
            }
            __syncthreads();
        }
    }
    if (i < 10) out[blockIdx.x * 10 + i] = keys[i];
}
