# BANG on the LAION 30M HBF page image

The serving path uses the original BANG-Base GPU kernels for preparing PQ lookup tables, navigating the graph, maintaining the worklist, publishing selected parents and reranking the full vectors of expanded parents. BANG publishes at most one parent per query per step. Four queries share one batch and one batch is in flight. Unchanged queries, ordering, FP16 database and independent exact squared-L2 top ten come from the LAION 30M comparison. [BANG source at the tested revision](https://github.com/karthik86248/BANG-Billion-Scale-ANN/tree/c0ac04c4596a4a189c96173b881596ad00193cbe/BANG_Base)

## Building the index

We use cuVS 26.06 ACE to construct one global graph from the 30M vectors on the single RTX 4060 Laptop GPU. ACE partitions vectors into 192 core/augment partitions to make construction fit. It builds the CAGRA subgraphs, provides global edges and exports the permutation back to the original row IDs. We retain a single fixed entry node for all queries. It is the vector nearest the mean in a database-only systematic sample of approximately 131k rows. The graph degree bound is 64, intermediate degree 96 and the ACE build quality parameter is 120. The earlier 1M BANG run used a cuVS Vamana graph. Both experiments run the BANG search algorithm. [cuVS ACE configuration and partitioning](https://docs.nvidia.com/cuvs/api-reference/c-api-neighbors-cagra)

We scan the entire directed graph from the fixed entry. For each inaccessible component, when present, the builder adds a connection from a reachable neighbor while preserving the existing reachability tree. A second full traversal checks coverage. A data check verifies the direction of the CAGRA permutation against the raw FP16 vectors. We translate **both** the source rows and all neighbor IDs back to original corpus order, remove repeated and self edges, and pack the original vectors and neighbor arrays into an actual 40,960,000,000-byte image. Each 4 KiB page contains three 1,284-byte records. The packing and connectivity counts are in `build/tier30/graph/layout.log`.

The only full-collection array on the GPU is the product-quantized navigation code array. The original host loader expected a separate graph with FP32 vectors, which would take 69.24 GB. The 30M adapter loads the metadata and the PQ array, and maps the page image for the graph and the full vectors. Other device allocations include codebooks, lookup tables, query/frontier state and a four-page staging buffer. The recorded GPU memory includes CUDA context and workspace; each accepted run checks the 7 GiB cap.

## Measures

The adapter emits actual selected parents and three host-clock boundaries at each publication. It records when the parent IDs arrive, when the concurrent sorting work completes, and when the reference host-file/H2D payload transfer completes. The HBF model substitutes for the last interval. The other software stages, control-ID movement, GPU kernels, unpacking/FP16 widening, final exact rerank and response completion remain on the measured timeline. The replay preserves overlap between HBF service and the independent sort. The single shared controller models 16 channels, 1,250 read units per channel, 4 KiB pages, 20 µs sense, QD 20,000 and 192 GB/s per channel. Pages coalesce within a batch. The modeled cache is empty at each new batch.

The reported transfer rate is physical issued bytes per modeled elapsed time. The page count per query equals physical batch issues divided by four. Individual page counts before coalescing, physical-page credit after sharing, per-query expansions and per-batch times are in the `*.summary.npz` files. `rounds` counts serial graph waves with at least one requested parent, including the common entry. `cold_rounds` counts waves that issue at least one previously unseen physical page. `wait_ms` is HBF service exposed after overlap. The companion `gpu_ms` column includes GPU work, synchronization, and retained serving software costs. The CPU audit recomputes FP64 distances over each query's real expanded parent vectors and validates the reported top-ten cutoff.

Held-out comparisons use 1,024 queries and 256 completed batches per run, with separate independent tuning queries for selecting the worklist range. Pooled QPS uses completed queries divided by the sum of batch times. P99 is over batch response times. Minimum and maximum throughput by repetition remain in the row outputs.

## Reproduction on this checkout

The BANG, CUDA and RAPIDS dependencies are shared with the 1M experiment. Run from the repository root. The scale-specific PQ and query assets reside under `build/tier30/graph`. The underlying page model is shared with the IVF experiments.

```bash
bench=experiments/laion-ivf-rabitq/tier-frontier/graph30
out=build/tier30/graph
mkdir -p "$out"
source "$bench/env.sh"
.venv/bin/python "$bench/queries.py"
.venv/bin/python "$bench/build.py"
g++ -O3 -std=c++17 "$bench/reach.cpp" -o "$out/reach"
g++ -O3 -std=c++17 -fopenmp "$bench/pack.cpp" -o "$out/pack"
flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python -u "$bench/ace.py" > "$out/ace.log" 2>&1
OMP_NUM_THREADS=4 .venv/bin/python -u "$bench/layout.py" > "$out/layout.log" 2>&1
```

Use `GROUP=cal QUERIES=256` for the independent calibration queries or the default `GROUP=test QUERIES=1024` for the held-out workload. Set `PQ_BYTES=128` or `PQ_BYTES=224` and use a distinct `REP` number for each repetition. The command `bash "$bench/run.sh" 32 64` measures L=32 and L=64. Repeating completed settings safely reuses their completion markers. Run `.venv/bin/python "$bench/analyze.py" test` to regenerate `frontier.csv` and the per-query/per-batch results. The optional CUPTI activity run uses `MODE=1` and `device.py L --pq WIDTH`.

The PQ builder trains the codebooks and encodes all 30,000,000 rows. Run `pq.py train --chunks WIDTH` and `pq.py encode --chunks WIDTH` for widths 128 and 224 using the local Python environment and the same GPU lock. Run `schedule.py 128` and `schedule.py 224` to collect the initial, independently calibrated worklist sweep. The additional L values near the held-out 95% crossing refine the observed operating curve. The experiment identifies the fastest *measured* feasible setting.

The initial sweeps coincided with offline SPANN construction. For the isolated sweep, `fixture.py` copies previously touched 4 KiB records byte-for-byte from the full graph image into a sparse CPU tmpfs mirror. Unseen records use the complete backing image. This keeps real NVMe stalls in the functional fixture from changing kernel clocks while preserving executed graph traversal, ID publication, native control and page conversion. All physical requests, including mirror hits, enter the cold HBF simulator at their measured dependency boundaries. The two code arrays can also be mirrored byte-for-byte in tmpfs during setup for fast index upload. GPU memory and measured service intervals are identical in representation either way.

```bash
.venv/bin/python "$bench/fixture.py"
.venv/bin/python "$bench/quiet.py"
.venv/bin/python "$bench/analyze.py" test --quiet-preferred
for width in 128 224
do
    PQ_BYTES="$width" MODE=1 REP=0 bash "$bench/run.sh" 76
    .venv/bin/python "$bench/device.py" 76 --pq "$width"
done
```

`quiet.py` collects repetitions 3 and 4 in forward and reverse order across widths and L values. In the reported run, the competing SPANN packer was suspended from 02:25:37 to 02:28:45 UTC and automatically resumed. `build/tier30/graph/quiet.log` records the window. Two extra worklist depths around the 95% crossing were measured during the same window, recorded in their `r3/r4` artifacts. Each point held the shared GPU lock. The frontiers pool these two repetitions by total queries divided by total batch time. Per-repeat ranges and earlier measurements are retained. The isolated sweep contains 30 configurations. The FP64 audit reports zero excess distance over the tenth nearest expanded vector at every setting. `build/tier30/graph/cupti_device.csv` separately reports the CUPTI sensitivity estimate that combines measured GPU activity with the dependency-aware HBF replay while omitting native host control.
