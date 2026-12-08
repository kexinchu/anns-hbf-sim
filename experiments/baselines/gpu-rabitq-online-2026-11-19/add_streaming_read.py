from pathlib import Path
r=Path('/home/kexin/gpu-rabitq-online-20261119');p=r/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu'
s=(r/'query_tile.cu').read_text().replace('#include <cstdint>','#include <cstdint>\n#include <cuda/atomic>')
start=s.index('template <int NumBits, bool WithEx, bool UseQueryByteLut');end=s.index('__inline__ __device__ float warpReduceSum',start)
a=s[start:end]
marker='  for (size_t vec_base = 0; vec_base < range_len; vec_base += num_threads) {'
assert marker in a
a=a.replace(marker,marker+'''
    // Coherent, read-only threshold consumption per warp/filter iteration.
    // No read-modify-write operation and no additional CTA/grid barrier.
    float fresh = 0.0f;
    if ((tid & 31) == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> ref(*const_cast<int*>(reinterpret_cast<const int*>(params.d_threshold + query_idx)));
      fresh = __int_as_float(ref.load(cuda::memory_order_relaxed));
    }
    threshold = __shfl_sync(0xffffffff, fresh, 0);
''',1)
s=s[:start]+a+s[end:];p.write_text(s);(r/'query_streaming.cu').write_text(s)
