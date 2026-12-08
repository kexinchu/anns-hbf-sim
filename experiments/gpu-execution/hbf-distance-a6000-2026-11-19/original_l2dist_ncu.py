"""One launch of the exact-distance kernel for Nsight Compute.

Run (profiling is admin-only on this machine):

  sudo ncu --target-processes all --kernel-name regex:l2dist \
    --section SpeedOfLight --section LaunchStats --section Occupancy \
    --section MemoryWorkloadAnalysis --section WarpStateStats \
    /home/kexin/GPU-CPU-ANNS/.venv/bin/python /tmp/l2dist_ncu.py
"""
import cupy as cp

src = r"""
extern "C" __global__ void l2dist(const float* __restrict__ X, const float* __restrict__ q,
                                  float* __restrict__ out, int K) {
  __shared__ float qs[96];
  if (threadIdx.x < 96) qs[threadIdx.x] = q[blockIdx.y * 96 + threadIdx.x];
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= K) return;
  const float* x = X + ((size_t)blockIdx.y * K + i) * 96;
  float s = 0.f;
  #pragma unroll
  for (int d = 0; d < 96; ++d) {
    float diff = x[d] - qs[d];
    s = fmaf(diff, diff, s);
  }
  out[(size_t)blockIdx.y * K + i] = s;
}
"""

B, K = 64, 16384
X = cp.random.random((B, K, 96), dtype=cp.float32)
q = cp.random.random((B, 96), dtype=cp.float32)
out = cp.empty((B, K), dtype=cp.float32)
kernel = cp.RawKernel(src, "l2dist")
kernel(((K + 255) // 256, B), (256,), (X, q, out, K))
cp.cuda.runtime.deviceSynchronize()
kernel(((K + 255) // 256, B), (256,), (X, q, out, K))
cp.cuda.runtime.deviceSynchronize()
