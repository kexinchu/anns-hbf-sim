# ANNS operation-level investigation: first CPU/SSD screen

2026-11-18, America/New_York. Actual new execution on kexin-server; no GPU used. This is a fixed-candidate storage/CPU-rerank diagnostic, not a new full CPU ANN engine or a complete research-opportunity search.

## Question and method

The operation under examination is turning already-known candidate records into physical read requests and making the returned records available to scoring. Competing explanations: minimizing bytes is sufficient; versus request granularity and completion order matter even with ordinary asynchronous I/O. A separate question asks whether early arrival of the final winning records enables a legal stopping decision.

Eight consecutive recorded requests from the existing BIGANN-1B 8-byte-code/R20k trace were used, without selecting favorable cases. Each retains 20,000 candidates and the same physical pages. The new execution uses the existing snapshotted per-device io_uring implementation, depth 32 total/16 per disk, four caller slots, no application cache, O_DIRECT, maximum extent 64 pages. Gap0 and gap8 run in ABBA order. Sources and input files are hashed. Raw files and original experiments are unchanged.

Each new run reads actual SSD data, gathers 132-byte records including cross-page records, computes exact integer L2 on CPU and selects deterministic top10. The query-generation/ADC stages are NOT rerun. All 32 outputs match the original full-path IDs/distances exactly, and payload hashes match across repetitions. The eight-query cohort has mean recall@10 0.90; it is not an independently quality-qualified 0.95 workload. It measures a fixed, already exposed trace.

## New observed results

All values below are per-query means over the same eight queries. MB is decimal. I/O envelopes include application queueing, kernel/device waiting and copies; they are not pure SSD or NAND service time.

| Execution order | Gap pages | Required pages | Actual MB read | Extents | I/O envelope ms | Final candidate-set top10 all available ms | Remaining observed page-completion tail ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 10,250.375 | 41.986 | 4,968.375 | 653.401 | 563.914 | 89.451 |
| 2 | 8 | 10,250.375 | 82.986 | 1,493.375 | 94.267 | 79.327 | 14.927 |
| 3 | 8 | 10,250.375 | 82.986 | 1,493.375 | 93.954 | 85.802 | 8.137 |
| 4 | 0 | 10,250.375 | 41.986 | 4,968.375 | 136.390 | 117.833 | 18.547 |

Gap coalescing almost doubles bytes while reducing extent count by about 70%. Both gap8 runs are faster than both gap0 runs here. The first gap0 run is much slower than the last, and remains in all records. No root cause is attributed to this state change. ABBA does not guarantee device-state equivalence. Do not turn this into a stable speedup, SLO capacity, or purely device-side effect.

The backend returns only after all required pages complete. Per-record readiness is reconstructed from the recorded copy-end of its containing page(s). In gap8, when all final candidate-set top10 records are available, about 92% of candidate records are already available. An omniscient observer could point to an 8.14–14.93ms remaining completion tail, but the runtime does not know these are the final winners at that instant. This tail is NOT demonstrated removable latency, and deleting work would change other completions.

Source inspection corrected another timing trap: backend2 `read_begin_ns` is stamped immediately before `r.add`, i.e. SQ preparation. It is not io_uring_enter, block issue or NAND start. At the hindsight final-top10 time, 8.70%/9.61% of actual read bytes have not reached this preparation point. These are observed not-yet-prepared bytes, not a measured safe-cancellation opportunity. Original replay field names containing `true_top10` mean exact top10 within the frozen shortlist, not exact global neighbors; `audit.py` records the corrected scope explicitly.

Detailed event storage, coverage analysis and trace serialization occur between requests. Equal instrumentation does not prove zero perturbation; therefore no serving-QPS headline is reported. The experiment reserves four equal 40,000-page buffers, raw buffers and event arrays, plus the snapshotted backend's depth-bounded buffers; RSS is in summary.json. Before/after diskstats are retained, but this screen has no per-request block-layer trace and does not identify a thermal, firmware or GC cause.

## Literature organized by operation, not hardware label

| Operation / design choice | Closest primary evidence | Current boundary |
|---|---|---|
| Wait for a search round versus use returned graph data immediately | [PipeANN, OSDI25](https://www.usenix.org/system/files/osdi25-guo.pdf) | Compute/I/O overlap and dynamic pipeline are established. Fixed-shortlist replay cannot establish a graph-dependency residual. |
| Admit a page now versus wait for a tighter threshold | [RaBitQ-SSD §4](https://arxiv.org/html/2610.02652v1) | Priority, merging, bounded concurrency and issue-time recheck already exist. |
| Decide refinement membership using uncertainty | [Recast §4–6](https://arxiv.org/html/2611.02765v1) | Query-specific uncertainty selection and fused memory-side work already exist. |
| Traverse one vector versus use a page as the graph unit | [PageANN](https://arxiv.org/abs/2509.25487), [official implementation](https://github.com/Dingyi-Kang/PageANN) | Page-node organization and metadata placement are established mechanisms; low page utilization alone is not a new design. Repository also documents LAANN look-ahead. |
| Stop after enough high-ranked results emerge | [Terminus, MLSys26](https://proceedings.mlsys.org/paper_files/paper/2026/hash/78834433edc3291f4c6cbbd2759324db-Abstract-Conference.html) | Rank-aware early stopping already has a direct predecessor; fixed exact output is a different contract, not a free advantage. |
| Fetch content only after final IDs versus during search | [ConStore, Oct 2026](https://arxiv.org/html/2610.21676) | Bounded candidate-stability prefetch, content grouping and page-aware fetch are covered. Content fetch is distinct from our raw-vector rerank. |

## Decisions

1. **Do not propose a new extent coalescer from this result.** Ordinary coalescing produces the observed improvement on the existing async backend. The new evidence refutes byte-count-only explanation for this trace; it does not establish novelty.
2. **Do not propose early return or cancellation from the final-winner tail.** There is no online exclusion evidence in this replay. Treating future winners as known violates the information contract. Recast, RaBitQ-SSD and Terminus also prevent claiming generic early termination as new.
3. **Keep one specific question unestablished, not promoted:** can semantic priority and physical coalescing conflict enough that ordinary page-priority admission loses after grouping, and can an online available signal resolve it? This experiment fixes candidates and has no bound-driven feedback, so it neither demonstrates that conflict nor tests a remedy. It is not yet a design or a request to run another parameter sweep.
4. **Graph/control dependencies remain untested here.** The server has DiskANN/BANG/Jasper source and existing graph files, but no new graph-search trace was produced in this screen. Do not extrapolate this fixed-ready result to PipeANN's causal setting.

No new systems mechanism passed the residual gate in this first operation-level screen. Stop the coalescing/early-winner proposals at their stated scope; do not stop the broader ANNS inquiry or call the empirical trace a paper-ready contribution.

## Evidence

Remote: `/home/kexin/anns-operation-screen-20261118/`.
Local: protocol, replay.py, audit.py, run.log, results/manifest.json, results/summary.json, results/audit.json; four run directories each retain eight per-query NPZ files, output hashes, exact answers, and diskstats. The native library and source snapshot remain in the remote source/ directory.

Existing full-path evidence was reread, not rerun: `native-anns-timeline-2026-11-18/RESULTS.md` and `native-anns-io-diagnosis-2026-11-18/DIAGNOSIS_MEASUREMENT_REVIEW.md`. Those already show ordinary per-device queues/io_uring improve the original storage path; our new run does not claim those improvements as its own.
