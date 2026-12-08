from pathlib import Path
r=Path('/home/kexin/gpu-rabitq-online-20261119');s=(r/'query_streaming.cu').read_text();start=s.index('template <int NumBits, bool WithEx, bool UseQueryByteLut');end=s.index('__inline__ __device__ float warpReduceSum',start);a=s[start:end]
a=a.replace('  float threshold = params.d_threshold[query_idx];','  float threshold = params.d_threshold[query_idx];\n  const float original_snapshot = threshold;\n  float coherent_snapshot = threshold;',1)
a=a.replace('    threshold = __shfl_sync(0xffffffff, fresh, 0);','''    fresh = __shfl_sync(0xffffffff, fresh, 0);
    asm volatile("" : "+f"(fresh));  // Retain the same coherent loads in all modes.
    if (vec_base == 0) coherent_snapshot = fresh;
    threshold = params.a_skip == 1 ? coherent_snapshot : (params.a_skip == 2 ? original_snapshot : fresh);''',1)
s=s[:start]+a+s[end:];marker='  if (!use_4bit) {\n';idx=s.index(marker,s.index('  kernelParams.ip_variant'));s=s[:idx]+'  kernelParams.a_skip = std::getenv("STREAM_MODE") ? std::atoi(std::getenv("STREAM_MODE")) : 0;\n'+s[idx:]
(r/'query_stream_control.cu').write_text(s);(r/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu').write_text(s)
