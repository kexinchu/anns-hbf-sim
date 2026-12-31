#include <cmath>

// Independent CPU replay of Bench.l2's warp order, including fused accumulation.
extern "C" void score_raw(const float* vectors, const float* query, int n, float* result) {
    for (int v = 0; v < n; ++v) {
        float lanes[32]{};
        for (int col = 0; col < 512; ++col) {
            float x = vectors[v * 512 + col] - query[col];
            lanes[col % 32] = std::fma(x, x, lanes[col % 32]);
        }
        for (int stride = 16; stride; stride >>= 1)
            for (int i = 0; i < stride; ++i)
                lanes[i] += lanes[i + stride];
        result[v] = lanes[0];
    }
}
