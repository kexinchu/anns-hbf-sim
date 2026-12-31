# GPU IVF–RaBitQ and a FusionANNS reranking port

The common retrieval path uses the existing cuVS IVF–RaBitQ adapter with INT8 DP4A long-code scoring, exact FP16 corpus vectors and FP32 L2 accumulation. The original GPU-native index is integrated in cuVS. [Shi et al.](https://arxiv.org/abs/2602.23999)

The adapter searches each real held-out microbatch once and passes exactly the same 256 scored IDs to each reranking policy. Each policy runs its own GPU exact scoring, page planning, result selection and completion handling. The trials randomize both search-depth/query-batch order and reranker order. Two passes enable a throughput repeatability check. The output saves every returned ID and page as well as synchronized GPU-plus-host times between physical I/O dependencies. QPS is closed-loop throughput at B=4, W=1, with no arrival queue or batch filling delay.

The fixed policy reads every page containing its 256 candidates in one demand wave. The feedback policy implements FusionANNS Algorithm 1 on our candidate source. Every 32 candidates it updates the exact top 10. It stops a query after its top 10 gains at most one ID for two consecutive rounds. The initial empty top 10 counts as changing by ten. All policies deduplicate physical pages across the four queries and retain pages across feedback rounds within a microbatch. The fixed-96 ablation reads the first 96 candidate vectors in one wave. The original FusionANNS uses PQ, CPU graph routing, CPU exact reranking and a locality-oriented SSD layout. This experiment transfers Algorithm 1 and its request-local page deduplication to a common IVF–RaBitQ GPU candidate pool, ID-ordered physical HBF data and a GPU reranker. The chosen width, stability threshold and number of stable rounds are local settings. [FusionANNS §4.2–4.3](https://arxiv.org/html/2409.16576v1#S4.SS2)

All 1M compressed codes reside in VRAM. The common 30M path retains sign codes and the first 6.5M long codes in VRAM. It reads cold long codes from HBF for a preliminary pool of 512 before taking the best 256 for full vector scoring. Raw vectors remain in HBF at both sizes. Fixture copies use original bytes outside measured intervals and the physical simulator replaces those transfers. The 16-channel controller has 1,250 read units per channel, global QD 20,000, 20 µs sense, 4 KiB pages and 192 GB/s effective per channel. Per-batch service sums GPU/software stage intervals and simulated media dependencies. Page counts include physical long-code and raw-vector reads at 30M. GPU/software time also includes Python and NumPy dispatch and page bookkeeping. The resulting throughput measures this implementation.

From the repo root run the following commands. The GPU device lock must be shared with other experiments.

```bash
source experiments/laion-ivf-rabitq/scale256/strongdram/env.sh
script=experiments/laion-ivf-rabitq/tier-frontier/ivf_frontier.py
lock=build/laion-ivf/scale/data/30m.gpu.lock
flock "$lock" .venv/bin/python "$script" --size 1 --n 1024 --probes 4 8 10 16 20 32 64 --repeat 2 --prewarm
flock "$lock" .venv/bin/python "$script" --size 30 --n 1024 --probes 160 180 320 350 480 --repeat 2 --prewarm
.venv/bin/python "$script" --report
```

The CSV and compressed arrays are in `build/tier-frontier/ivf/`. Repetitions reuse the 1,024 unique held-out queries in the same canonical order in the saved arrays. Durations in the CSV are milliseconds per batch. `device_wait_ms` measures HBF waiting and `gpu_sw_ms` includes GPU work and software overhead. `min_run_qps` and `max_run_qps` use the two individual passes and `qps` uses their pooled elapsed times. The importer verifies candidate hashes across policies and checks the 1M truth against the independent graph ground-truth file.

The final timing passes prewarm the off-clock host fixture. The 1M raw fixture is copied to anonymous host RAM. At 30M a warm scan collects actual pages at all tested probe depths and caches their original bytes in host RAM. Every timed search still executes the GPU scan and still issues the HBF read dependency for each raw or cold code page. The temporary host fixture never supplies retrieval decisions. A validation pass recomputes exact CPU distances on 40 output rows per point and compares all raw-page sets to the actually reranked candidates. It checks top-10 uniqueness and all candidate duplicates. The 1M depth of four probes sometimes returns fewer than 256 distinct IDs in the native top-256 slots, so this diagnostic depth is excluded from strict frontier comparisons.
