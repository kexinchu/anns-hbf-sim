#pragma once

#include <cuda_bf16.h>
#include <cstdint>

// Experimental 512-dimensional, six-bit long-code refinement. The sign bit,
// filtering, score correction and final selection stay in the native kernel.
struct LongDotScratch {
  static constexpr int groups = 128;

#if defined(ANN_LONG_DOT_BF16)
  __nv_bfloat162 query[groups * 2];
#elif defined(ANN_LONG_DOT_INT8)
  int query[groups];
  int max_abs_bits;
#endif

  __device__ void load(const float* q, int thread, int threads)
  {
#if defined(ANN_LONG_DOT_BF16)
    for (int i = thread; i < groups * 2; i += threads)
      query[i] = __floats2bfloat162_rn(q[2 * i], q[2 * i + 1]);
    __syncthreads();
#elif defined(ANN_LONG_DOT_INT8)
    if (thread == 0) max_abs_bits = 0;
    __syncthreads();
    float max_abs = 0;
    for (int i = thread; i < 4 * groups; i += threads) max_abs = fmaxf(max_abs, fabsf(q[i]));
    for (int i = 16; i > 0; i /= 2)
      max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffff, max_abs, i));
    if (thread % 32 == 0) atomicMax(&max_abs_bits, __float_as_int(max_abs));
    __syncthreads();
    const float inverse = 127.f / fmaxf(__int_as_float(max_abs_bits), 1.0e-10f);
    for (int i = thread; i < groups; i += threads) {
      unsigned packed = 0;
      for (int j = 0; j < 4; ++j) {
        int value = __float2int_rn(q[4 * i + j] * inverse);
        packed |= (unsigned(value) & 255u) << (8 * j);
      }
      query[i] = static_cast<int>(packed);
    }
    __syncthreads();
#endif
  }

  __device__ __forceinline__ float dot(const uint8_t* code,
                                       const float* q,
                                       int first,
                                       int end,
                                       int lane) const
  {
#if defined(ANN_LONG_DOT_BF16)
    __nv_bfloat162 sum = __float2bfloat162_rn(0.f);
#elif defined(ANN_LONG_DOT_INT8)
    int sum = 0;
#else
    float sum = 0;
#endif
    for (int group = first + lane; group < end; group += 32) {
      // Four six-bit values occupy three bytes, in big-endian bit order.
      const uint8_t* p = code + 3 * group;
      const unsigned word = (unsigned(p[0]) << 16) | (unsigned(p[1]) << 8) | p[2];
      const unsigned a = word >> 18;
      const unsigned b = (word >> 12) & 63u;
      const unsigned c = (word >> 6) & 63u;
      const unsigned d = word & 63u;
#if defined(ANN_LONG_DOT_BF16)
      sum = __hfma2(query[2 * group], __floats2bfloat162_rn(float(a), float(b)), sum);
      sum = __hfma2(query[2 * group + 1], __floats2bfloat162_rn(float(c), float(d)), sum);
#elif defined(ANN_LONG_DOT_INT8)
      sum = __dp4a(query[group], static_cast<int>(a | (b << 8) | (c << 16) | (d << 24)), sum);
#else
      sum = fmaf(q[4 * group], float(a), sum);
      sum = fmaf(q[4 * group + 1], float(b), sum);
      sum = fmaf(q[4 * group + 2], float(c), sum);
      sum = fmaf(q[4 * group + 3], float(d), sum);
#endif
    }
#if defined(ANN_LONG_DOT_BF16)
    float2 result = __bfloat1622float2(sum);
    return result.x + result.y;
#elif defined(ANN_LONG_DOT_INT8)
    return float(sum) * (fmaxf(__int_as_float(max_abs_bits), 1.0e-10f) / 127.f);
#else
    return sum;
#endif
  }
};
