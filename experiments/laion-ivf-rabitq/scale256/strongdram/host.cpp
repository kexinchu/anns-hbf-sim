#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <numeric>

constexpr int dim = 512;
constexpr int candidates = 256;

extern "C" void gather_vectors(const uint16_t* vectors, const int64_t* ids,
                               uint16_t* pinned, int count, int workers) {
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int i = 0; i < count; ++i) {
        std::memcpy(pinned + i * dim, vectors + ids[i] * dim, dim * sizeof(uint16_t));
    }
}

// Each lane accumulates the same 16 elements as the GPU reference warp.
// The horizontal tree reproduces shuffle-down offsets 16, 8, 4, 2, 1.
static inline float distance(const uint16_t* x, const float* q) {
    __m256 sum[4] = {};
    for (int j = 0; j < dim; j += 32) {
        for (int k = 0; k < 4; ++k) {
            const int off = j + k * 8;
            __m128i half = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + off));
            __m256 d = _mm256_sub_ps(_mm256_cvtph_ps(half), _mm256_loadu_ps(q + off));
            sum[k] = _mm256_fmadd_ps(d, d, sum[k]);
        }
    }
    __m256 eight = _mm256_add_ps(_mm256_add_ps(sum[0], sum[2]), _mm256_add_ps(sum[1], sum[3]));
    __m128 four = _mm_add_ps(_mm256_castps256_ps128(eight), _mm256_extractf128_ps(eight, 1));
    __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}

extern "C" void cpu_rerank(const uint16_t* vectors, const int64_t* ids,
                           const float* queries, float* scores, int64_t* result,
                           int batch, int workers) {
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int i = 0; i < batch * candidates; ++i) {
        scores[i] = distance(vectors + dim * ids[i], queries + dim * (i / candidates));
    }
    for (int q = 0; q < batch; ++q) {
        std::array<int, candidates> order;
        std::iota(order.begin(), order.end(), 0);
        const float* row = scores + candidates * q;
        std::partial_sort(order.begin(), order.begin() + 10, order.end(),
            [&](int a, int b) {return row[a] < row[b] || (row[a] == row[b] && a < b);});
        for (int j = 0; j < 10; ++j) result[10 * q + j] = ids[candidates * q + order[j]];
    }
}
