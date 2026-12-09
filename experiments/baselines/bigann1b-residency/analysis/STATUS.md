# BIGANN-1B deployment screen — incomplete, 2026-11-15

No deployment-necessity or OSDI impossibility conclusion is established. This is an evidence ledger, not a completed four-deployment frontier.

## Verified evidence

The official 1B corpus and 10,000 official queries/GT were used. Full-query GPU+SSD recall is 0.9522 with 50,000 rerank candidates and 0.95886 with 100,000 candidates. The fully loaded resident residual-PQ configuration achieved 0.07203 recall and fails quality. PQ/OPQ, residual/additive and hierarchical screens reject only their trained configurations and reconstruction-distance scoring; optimistic GT100 screens are not full-library recall measurements. Their approximately 0.949 upper bounds include perfect performance on all untested queries and must not be described as measured recall.

Protocol: Recall@10 >= 0.95; P99 <= 100 ms; open-loop Poisson arrivals; 60 s warmup; at least 120 s and 1,000 measured arrivals; seeds 41231–41233; latency includes queueing and drain; two query workers; 16 direct-I/O read workers. Rates 1 and 2 QPS were measured. Every reported SSD point fails the P99 condition. This does NOT prove zero feasible QPS under all implementations or loads.

Latest GPU+dual-NVMe fused-score/native-gather points have P99 301.8–355.7 ms. Latest CPU+dual-NVMe native-gather points include P99 795.7 ms to 47.79 s; the long-tail outlier remains included and unexplained. Exact files and individual values are in final-measured-points.csv. Whole-node power remains unverified; an implausible GPU power sensor reading is not a node-power measurement.

Software checks: native record copying reduced gather overhead; fused residual scoring preserved all per-query hit counts and page counts in the collected profiles. A smaller exact IMI routing implementation did not improve performance. Python LRU caches of 512 MiB and 4 GiB payload had about 0.6% and 4.1% page hits on the first 2,000 tuning queries and did not improve average service time. This does not rule out stronger native caches, admissions or asynchronous implementations.

## Model boundary

fused-bank-model-sensitivity.csv contains 504 UNCALIBRATED scenario points, separately from measurements. It assumes page-key modulo 64/256/1024 banks, 5/20 us serial sense per bank, aggregate 64/384 GB/s transfer, two workers, and a whole-query sense-before-transfer barrier. It preserves measured non-I/O phases but omits HBF protocol/control costs and I/O unpacking, and does not model GPU contention, true layout, buffering, thermal limits or power. It is neither physical HBF validation nor a rigorous upper/lower bound.

Within this grid the existing 50k strategy reaches maximum tested passing offered rates of 16–32 QPS; 100k reaches no passing sampled rate to 8 QPS. The strongest measured SSD candidate-budget choice (50k) remains the better of these two model choices. Thus this grid provides NO example where changing the candidate budget is necessary to win. It does not cover every filtering/refinement strategy or establish that no such interval exists.

The OCP v0.7 document describes AXI over UCIe, not merely NVMe. Its interface figures are not measured random-read service parameters for this experiment. Source: https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf (sections 4.2, 5.1.2, 5.2, 5.3). Model bank counts/sense times remain explicit assumptions.

## Remaining gate

The strongest-resident-baseline gate is not closed. Tested failures cannot prove that every feasible compressed index fails. The current CPU/GPU SSD implementation is a custom IMI prototype, not an exhaustive comparison to mature optimized ANNS systems; cache/async coverage is limited. Qualified resident throughput points are absent. HBF has no calibrated device timing. Consequently the chart is a partial deployment screen, not the requested completed throughput frontier, and cannot justify controller redesign or a universal rejection of HBF+ANNS.


## Bounded stop decision after independent review (2026-11-15)

STOP the present research candidate and repetitive configuration sweeps: no tested result shows that HBF must change filtering/reranking strategy to win. This is an investment decision under the requested stopping rule, NOT proof that all HBF+ANNS designs fail, NOT exclusion of BIGANN-1B, and NOT completion of a calibrated four-deployment necessity gate. No qualifying all-resident configuration was found; that is not an exhaustive impossibility result. A concrete new baseline with an explicit complete-state memory budget can reopen this screen.

Two independent read-only reviews (anns and audit) agreed that the fixed-codec failures and uncalibrated two-budget comparison justify this bounded stop, but do not close the universal residency gate or establish an OSDI impossibility claim. Prefix recalls for additive/hierarchical screens are tabulated in codec-screen-audit.csv; they are far below the early-stopping full-query upper bound near 0.949. GT100 screens do not automatically bound a different routing/filtering policy that removes false positives.

GPU memory reconciliation was checked live: nvidia-smi reports 8188 MiB total / 7807 MiB free, whereas CUDA memGetInfo and device totalGlobalMem report 8,186,822,656 bytes total and 8,078,753,792 free before index loading. The prior resident experiment used this CUDA-visible budget and had 50,855,936 bytes free after loading 4,000,000,000 code bytes plus 4,000,000,000 ID bytes. Use the CUDA allocation figures for residency; do not equate the nvidia-smi total with allocator capacity.

Warmup protocol clarification: the measured replay waits for all warmup futures and drains its executor before starting the measurement epoch. The model likewise rebases empty/drained queues to time zero for the measurement epoch. Warmup advances RNG state, but has no modeled persistent cache. This matches the current warmup-drain protocol, not a continuous undrained steady-state experiment. Retain this limitation when interpreting model SLO points.

All experiment processes were observed finished before this decision; no additional server run is being launched. Whole-node power and CPU tail-anomaly causes remain unresolved. The figure deliberately shows invalid measured points and an uncalibrated model, rather than labeling these as a completed qualified frontier.
