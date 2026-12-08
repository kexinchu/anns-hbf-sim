# A6000 distance-kernel reproduction

Remote measured on cloudsys02 GPU 1; no concurrent compute contexts at launch. B=64, K=16384, D=96; 256 threads/block. 10 warmups per format, 3 rotating rounds of 30 CUDA-event launches. Values below average the three round means.

Recovered original FP32 kernel: `original_l2dist_ncu.py`. BF16 and E4M3 are reconstructed load-conversion variants, not recovered original screenshot source. Queries and arithmetic stay FP32; conversion of storage is outside timing. Seed 20261119; uniform random [0,1).

| Format | mean ms | round range ms | speedup vs FP32 | effective GB/s | TFLOP/s (2D) |
|---|---:|---:|---:|---:|---:|
| fp32 | 1.436897 | 1.409666–1.454933 | 1.000 | 280.22 | 0.1401 |
| bf16 | 0.416198 | 0.404105–0.422298 | 3.452 | 483.73 | 0.4837 |
| fp8 | 0.885748 | 0.881664–0.893371 | 1.622 | 113.65 | 0.2273 |

FP8 is slower than BF16 on this implementation. CUDA cuda_fp8.hpp lines 461–510 uses the software E4M3 conversion branch below SM89; the A6000 is SM86. This establishes a conversion-path difference, not a profiler attribution of all latency.

Accuracy check: first query, first 1024 distances, compared to FP32. BF16 median relative error 0.0306%, top32 overlap 32/32; E4M3 0.5228%, 31/32. This is not ANN recall.

Bandwidth is logical candidate bytes/time, not measured DRAM traffic. TFLOP/s follows screenshot 192 operations/candidate; including subtraction gives 288 operations/candidate. This is kernel-only, not HBF or ANNS end-to-end latency. Original screenshot timings are supplied by user and not rerun here.

Raw result, generated CUDA, source hashes, device/software details: result.json, kernel.cu, benchmark.py.
