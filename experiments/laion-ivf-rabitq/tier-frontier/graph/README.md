# BANG-Base with a page-backed HBF graph

The benchmark runs the [authors' BANG-Base CUDA implementation](https://github.com/karthik86248/BANG-Billion-Scale-ANN/tree/c0ac04c4596a4a189c96173b881596ad00193cbe/BANG_Base), revision `c0ac04c4596a4a189c96173b881596ad00193cbe`. Its ADC, worklist management, one-parent-per-query graph expansion, early parent publication, and exact rerank kernels are the original code. We set the host worker count to four for batch four. The GPU stores the 256-byte PQ codes, codebooks and query workspace. Each expanded node contributes a complete vector to the upstream reranker. L sets the worklist length. The number of reranked nodes varies per query.

cuVS 26.06 constructs the Vamana graph over the shared LAION 1M FP32-expanded FP16 database, R=64, visited size 128, queue size 255, two insertion passes, pruning factor 1.2, maximum batch fraction 0.005. The exporter stores the graph adjacency, which we deduplicate without changing the directed edge set. We train 256 independent 2D eight-bit product subquantizers on 16,384 seeded base vectors with 12 Lloyd iterations and assign each row to its closest center by exact lookup. All evaluation uses the 1,024 queries in `graph-v1/query.npy[:1024]` and the corresponding independently computed exact L2 top ten.

## Physical layout and measurement

Each 4 KiB HBF page stores three 1,284-byte records. A record contains its 512 FP16 coordinates, degree and 64 neighbor slots. Consecutive node IDs share a page. The file-backed HBF adapter gathers real pages into a four-page transfer buffer, then unpacks the original FP16 vectors to FP32 and distributes the neighbors on the GPU. These kernels feed native BANG in place of the original host gather. Files and host buffers emulate data contents. The HBF execution model uses the project's 16-channel, 20,000-unit controller with 20 µs sense and 192 GB/s per channel. Pages coalesce within a batch, with no cross-batch cache. W=1, B=4, all four queries complete together.

The main point uses the unprofiled end-to-end host clock. For each dependent expansion it measures when the selected parent IDs reach the host, the remaining time for the independent native GPU sort/merge, and the wall time of the functional file gather and H2D payload transfer. We exclude precisely the latter fixture interval, then replay each actual group of page IDs through the HBF controller with the remaining sort/merge overlapping service. Kernel launch and selection, CPU control, transfer of control IDs, GPU conversion and final result synchronization stay in the endpoint. There is one extra stream fence per round to measure the sort overlap. Hardware page submission itself is represented by the controller. The recorded software/GPU time therefore includes control latency. Dedicated GPU compute time comes from a separate CUPTI run on the same requests. The alternate `kernel_hbf_qps` uses the active device stages with the same physical-page replay. It excludes host control and launch gaps between dependent stages. Native host-DRAM QPS uses the unprofiled original backing layout separately. The final ID sets and rank differences are audited against native BANG. Identical LAION vectors under different IDs can exchange positions. Recall is calculated from each main run’s actual IDs. The primary and CUPTI runs each use their own recorded parent waves. The summary reports how many batches chose different parents across the two executions. A separate CPU audit recomputes FP64 distances over every expanded parent and checks that each main top ten attained the exact frontier cutoff.

Summary output resides at `build/tier-frontier/graph/frontier.csv`. Each `L*.summary.npz` stores answers, hit counts, issued pages, and both software and device service times per batch. The original native timings, adapter clock cuts, and CUPTI kernel activity timestamps are retained alongside them.

## Reproduction

Run from the repository root. The build uses the local archived CUDA runtime and CUPTI, the recovered NVCC compiler in `build/delta30/kernel/toolchain`, and the existing cuVS environment. Dependencies can be installed into the experiment folder with the repository Python.

```bash
base=build/tier-frontier/graph
bench=experiments/laion-ivf-rabitq/tier-frontier/graph
mkdir -p "$base"
git clone https://github.com/karthik86248/BANG-Billion-Scale-ANN.git "$base/upstream"
git -C "$base/upstream" checkout c0ac04c4596a4a189c96173b881596ad00193cbe
.venv/bin/python -m pip install --no-deps --target "$base/deps" faiss-cpu==1.16.1 packaging scipy==1.18.1 nvidia-cuda-cccl-cu12==12.9.27
source experiments/laion-ivf-rabitq/scale256/strongdram/env.sh
.venv/bin/python "$bench/build.py"
PYTHONPATH="$base/deps" .venv/bin/python "$bench/prepare.py" pq
(
  shared="$PWD/build/laion-ivf/tools/cagra-26.06"
  export PYTHONPATH="$PWD/build/strongdram/python:$shared"
  export LD_LIBRARY_PATH="$PWD/build/laion-ivf/tools/compat:$(find "$shared" -type d \( -name lib -o -name lib64 -o -name '*.libs' \) | paste -sd:):$CUDA_PATH/lib"
  flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python "$bench/vamana.py"
)
.venv/bin/python "$bench/prepare.py" graph --vamana "$base/vamana.bin"
bash "$bench/run.sh" 10 12 16 18 20 24 48 96 160
.venv/bin/python "$bench/replay.py" 10 12 16 18 20 24 48 96 160
.venv/bin/python "$bench/check.py" 10 12 16 18 20 24 48 96 160
```
