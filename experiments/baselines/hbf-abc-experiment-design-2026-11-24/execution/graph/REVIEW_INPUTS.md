# Graph first-round review inputs

Review the **formal-v5** executable snapshot, not the mutable top-level engine or earlier smoke versions. This is the graph half of the six-cell experiment; it does not establish an architectural winner or an HBF controller requirement.

## Reproducible artifacts

- `revisions/formal-v5/sha256.json`, `CHANGE.json`, `graph/{run,engine,assets,check_cpu}.py`, and `model/hbf_model.py`: frozen executable sources.
- `formal-suite-v5/orchestrator-source.py`, `orchestration.json`, `jobs.json`: actual randomized repetition blocks and commands. Main A/B/C each use 128 queries, q[4608:4736], 32 outstanding queries, 8 GiB. Controls follow the main blocks.
- `formal-suite-v5/*/summary.json`, `answers.npy`, `distances.npy`, `timeline.jsonl`: exact returned results, runtime/source hashes, per-window state, and causal phase/read records. A additionally retains `routes.npy` on the server.
- `formal-suite-v5/ANALYSIS.json`: postprocessing checks that every model clock equals the sum of measured GPU phase envelopes and its conditional read barriers; checks logical/delivery byte identities, unique finite outputs, address-known ordering, and charged budget. `ANALYSIS.partial.json` is explicitly a progress snapshot.
- `SUMMARY.json`: aggregate statistics, CPU/GPU equality comparisons, profiles, and event audits. A partial file is not a completion certificate.
- `cpu_checks/{B,C,Cw16}-eval4096/{summary.json,answers.npy,distances.npy}`: CPU functional quality on q[4608:8704]. These do not measure GPU4096 throughput.
- `revisions/cpu-bc-start/PROVENANCE.json`: CPU4096 processes had already loaded an earlier engine before A-only changes. The reconstructed loaded source matches the hash recorded by contemporaneous GPU B/C smoke runs; this is reconstructed provenance, not an originally archived launch snapshot.
- `frozen-tune-{A,BC,C-wide16}.json`: training-only configuration selection, no evaluation-based retuning.
- `cache-smoke-A32-p1408-v2/independent-output-audit.json`: prior real LAION GPU32 outputs and a CPU q0 replay using its actual graph-selected region route. This checks one route, not exhaustive algorithm equivalence.
- `formal-suite-v5/A-rep0/independent-output-audit.json`: held-out q4608/4609 CPU replay using actual GPU routes, exact ordered top10 equality; records both GPU-run and CPU-auditor source hashes.
- `formal-suite-v5/direct-FP64-output-audit.json`: all 18 completed runs checked against direct FP64 L2 of the original returned FP32 vectors. `audit_final_distances.py` does not import the graph engine or Assets. This validates reported distances, not exhaustive candidate-generation quality.
- `evidence/input-full-sha256.json`: full readonly source data/index hashes and logical arenas. Ground truth is shared `gt-v3/exact_l2_ids.npy` (SHA256 `84f3edc94d690d92f27fca30d8f8825bb4517ac502a44e41637ffb2822154405`).

## Mechanism checks to reproduce independently

1. Slice the CPU4096 answers to q[4608:4736] and compare every ordered ID with GPU128 B/C/Cw16; do not settle for equal recall. Recompute returned distances directly from original FP32 vectors in FP64.
2. Confirm A is graph-routed region scanning. All routed code addresses are known at the one batch-routing producer stage; repeated tile admissions must not count as new algorithm dependencies. Raw rerank is a later genuine address producer. B packages code and adjacency in one request and preserves cross-region exits; C successor IDs arise from actual adjacency and GPU frontier updates.
3. A's real GPU cache includes only code slots and validity; B/C include adjacency too. All-invalid post-warmup state must be restored. A cache hit must use a real filled GPU array, not CPU backing data. Union misses are fetched once, made visible, scattered/marked valid, then gathered with measured GPU work. Cross-query sharing is therefore actual, not only modeled byte deduplication.
4. Verify one shared RMM limiter covers CuPy/native cuVS. The 64 MiB receive buffer, pending payload destinations, actual allocation, and CPU-backed logical metadata charge must stay within 8 GiB. Payload materialization replaces its pending reservation rather than double counting it. These prototype visited arrays are not a minimum memory lower bound.
5. Validate L3/P3 full-event **trace32 diagnostic** lifecycle and resource constraints with `audit_events.py`. Their exact per-kind bytes are not main128 counters. Main128 totals remain exact, but mixed region package subkind miss counts are not an exact physical-byte partition.
6. Contrast Nsight kernel intervals with CUDA-event envelopes. Python launches, CuPy synchronization/control and sorting can dominate the reference implementation. Kernel interval union is not SM utilization or an automatically achievable overlap oracle. Functional H2D and explicit D2H feedback bridges are measured separately and excluded from main model clocks.

## Claims this evidence cannot support

- No real HBF, HBM GPU, calibrated GPU-HBF link, or final end-to-end HBF throughput was measured. The actual GPU is an RTX A6000 with GDDR6. L3/P3 are conditional 3 TB/s serial-window models; `performance_ready=false` is intentional.
- The eight-GiB point permits a compressed native resident CAGRA baseline. It does not force graph metadata offloading. Cold lazy loading must not be advertised as an unavoidable steady-state penalty.
- No full-page-drain cache, raw cross-window cache, fully native graph kernels, or strongest asynchronous pipeline was exhausted. Repeat senses or prototype launch overhead cannot establish a controller or architectural bottleneck.
- A's independent quality scope is GPU512 training plus GPU128 evaluation and bounded CPU checks. B/C additionally have CPU4096 functional evaluation. Nothing here silently upgrades to six cells × full4096 GPU × the complete planned resource grid.

The parent experiment owns native CAGRA, IVF-PQ, and IVF-RaBitQ controls and the cross-family comparison. This review must keep their optimized implementation separate from the graph reference engine's expensive phase envelopes.
