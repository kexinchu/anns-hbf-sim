from pathlib import Path
r=Path('/home/kexin/gpu-rabitq-online-20261119');p=r/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu'
s=(r/'query_tile.cu').read_text()
start=s.index('template <int NumBits, bool WithEx, bool UseQueryByteLut');end=s.index('__inline__ __device__ float warpReduceSum',start)
a=s[start:end].replace('  const int candidate_count =','  int candidate_count =',1)
insert='''  // Consume a fresh shared threshold immediately before costly refinement.
  // This synchronizes only the existing CTA, not the grid or stream.
  __shared__ float fresh_threshold;
  __shared__ int kept_count, keep_prefix[32];
  if (tid == 0) {
    fresh_threshold = __int_as_float(atomicAdd((int*)(params.d_threshold + query_idx), 0));
    kept_count = 0;
  }
  __syncthreads();
  for (int tile = 0; tile < candidate_count; tile += num_threads) {
    int pos = tile + tid, vi = 0;
    float ip0 = 0, lb = INFINITY;
    if (pos < candidate_count) {
      vi = shared_candidate_indices[pos]; ip0 = shared_candidate_ips[pos];
      float3 f = reinterpret_cast<const float3*>(params.d_short_factors)[cluster_start_index + vi];
      lb = f.x + q_g_add + f.y * (ip0 + q_k1xsumq) - f.z * q_g_error;
    }
    bool keep = pos < candidate_count && lb < fresh_threshold;
    unsigned mask = __ballot_sync(0xffffffff, keep);
    int lane = tid % 32, warp = tid / 32;
    if (lane == 0) keep_prefix[warp] = __popc(mask);
    __syncthreads();
    if (tid == 0) {
      int z = kept_count;
      for (int w = 0; w < num_threads / 32; w++) {int v = keep_prefix[w];keep_prefix[w] = z;z += v;}
      kept_count = z;
    }
    __syncthreads();
    if (keep) {
      int dst = keep_prefix[warp] + __popc(mask & ((1u << lane) - 1));
      shared_candidate_indices[dst] = vi;shared_candidate_ips[dst] = ip0;
    }
    __syncthreads();
  }
  candidate_count = kept_count;
'''
marker='  if (candidate_count == 0 && params.pairs_query_major) {'
assert marker in a;a=a.replace(marker,insert+marker,1);s=s[:start]+a+s[end:];p.write_text(s);(r/'query_recheck.cu').write_text(s)
