# B/C evidence audit: regular scans and search-progress locality

2026-11-23. Artifact/source audit plus completed timing-free remote CPU accounting, not new GPU or HBF performance evidence. Historical measurements below were reopened; numerical claims retain their original scope. After explicit upload/run authorization and independent source review, the accounting ran once on cloudsys02, pinned to CPU1 with OMP/OpenBLAS one thread, exited zero, and produced all 71,680 query/policy/capacity rows. Local work was restricted to source/metadata inspection, input/output hashes and artifact preparation/retrieval; numerical accounting and summarization ran remotely.

## Decision at this checkpoint

**C has a complete, locally available real search trace suitable for reproducible timing-free accounting. It does not yet provide a counterexample against the strongest compatible AiSAQ/PipeANN/block-search family.** The trace has actual expansion order, causally restricted queue snapshots, page maps and answers. A first-touch information-release witness can be extracted without assuming bank-buffer retention or a device timing model. A witness beyond top-8 candidate lookahead is narrower than a winning layout or prefetch design.

**B has substantial real paired execution evidence, including negative dense-work controls and improved regular scans, but no matched coarse-versus-fine pruning experiment that establishes the requested whole-system residual.** Changing a fixed shortlist into a dense union has already lost in the inspected low-reuse workloads. Changing list granularity/pruning while holding recall and all resource budgets fixed has not been validated by those consumption-only results.

Missing paired evidence is not proof that no residual exists. No FTL/controller design follows from this audit.

## Correctness/calibration gate: closed

The live [acceptance ledger](../anns-hbf-sim/docs/ACCEPTANCE.md) still states `performance_ready = false`, marks Performance CLOSED, and forbids QPS/P99 or HBF superiority claims from the scaffold. Current calibration is A6000 GDDR6 dependent-load observations, without fitted/held-out HBM/HBF validation; GPU distance/top-k equivalence does not change the gate. The [README](../anns-hbf-sim/README.md) likewise states that performance experiments remain disabled. I did not execute that simulator or any historical HBF timing replay.

Consequently, old model results identify scoped failed proposals or open questions **inside their old model**; they cannot authorize fresh timing claims. New accounting below measures page requests/bytes/cache occupancy only. It does not identify NAND senses, bank conflicts, overlap, latency, or an optimum controller.

## C: exact available trace and provenance

All paths in this table are relative to `/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/`.

| Artifact | Verified role / boundary |
|---|---|
| `hnsw-prefetch/holdout_causal.json.gz` | 8,785,458 bytes; 1,024 actual SIFT1M query records, 68,193 waves in archived metadata. SHA256 currently matches `f616163345ec29369a928dc9b42b8040cddbdac090eed1e306dc7b0622dd1d79`. |
| `hnsw-prefetch/trace_metadata.json`, `TRACE_SCHEMA.md`, `build_traces.py` | efSearch64, M16 ancestry; queue snapshot after parent pop/current visited marking, before current distance evaluation. Archived native-answer-set agreement=1.0 and recall@10=0.9583984375. These historical agreement values were not independently rerun in this audit. |
| `hnsw-prefetch/holdout_query_ids.npy` | Original benchmark row IDs. Historic split excludes train4096, validation256, old test1024, confirm1024; content-disjoint assertion is in generator. Today these are exposed evidence, not fresh scientific holdout. |
| `hnsw-prefetch/holdout_frontier.json.gz`, `frontier_metadata.json` | Full current-wave nodes and their unvisited neighbor lists before scoring. 74,028,072 compressed bytes; available locally for a later stronger address-pool check. Not required by the initial accounting script. |
| `hnsw-layout-diagnosis/objective_long_0.npy` | Gorder vector-ID→page mapping used by the published causal experiment. Current SHA `87ebfe7010f48b9b72284cd3fc7bd3dd7a0d35a31414e7220be6ee3e3f212d82`, equal to `objective_final_selection.json`. |
| `hnsw-layout-generalization/layouts/porder4096_strict.npy` | Vector-ID→slot permutation; divide by eight for the published page map. Current SHA `b5bda6d52878ead1057d7ed4dd7e2aa1b7e41c4b29473ad6e712a5e38880744b`, equal to `final_manifest.json`. |
| `hnsw-layout-generalization/data/` | Local original HDF5, `base.npy`, `adjacency.npy`, `upper_node_mask.npy`, FAISS `sift_hnsw_m16.index`, split IDs/answers. Index is 656,258,362 bytes; HDF5 525,128,288 bytes. Input source URL and generator hash are recorded in `trace_metadata.json` one directory up. |

The real layout contract is 512-byte FP32 vectors, eight per abstract 4 KiB page, one copy of every vector. Those are saved offline page maps, **not verified physical HBF bank placement**. No bank mapping is used in this new accounting. Upper-layer vectors and graph adjacency were resident in the original experiment. The resident-mask metadata reports 62,403 vectors / 31,950,336 payload bytes; graph, visited/heap/control, maps and scratch must be added to any deployment budget. At SIFT1M the corpus itself is HBM-resident-feasible; this is a causal-workload diagnostic, not a capacity-motivated HBF deployment.

Each query contains `demands[t]`, `predictions[t][rank]`, `queue[t]`, `parents[t]`, `compute_counts[t]`, `answers`, and its original `query_id`. Predictions use at most eight already-scored candidate nodes; they cannot use current-frontier distances. Native dependency is therefore often a **ranking-information dependency**, not adjacency I/O: adjacency is already resident, but the next winning candidate may be discovered by the current distances. Draining earlier full pages cannot reveal those uncomputed scores. Reading/scoring more page mates or neighbor codes can change that fact, but changes the baseline execution and must be validated closed-loop.

## C: completed reproducible accounting, strongest controls first

Source: [bc_trace_accounting.py](bc_trace_accounting.py). It refuses to overwrite an output directory, asserts archived trace/layout hashes, checks all layout pages contain eight vectors and Porder is a complete permutation, and preserves per-query cold starts and saved wave order. No query concatenation, artificial synthetic page packing, future-distance oracle policy, or HBF time parameters are present.

Executed remote CPU command after source review (four named inputs copied unchanged):

```sh
python3 bc_trace_accounting.py \
  --trace holdout_causal.json.gz --metadata trace_metadata.json \
  --gorder objective_long_0.npy --porder porder4096_strict.npy \
  --output bc-output-v1
```

The common total host-page budget is 4 KiB plus 0/64 KiB/256 KiB/1 MiB/4 MiB. Existing graph/queue/control memory is shared by all policies, not declared free. The script compares original vector-request order, within-wave page coalescing, and coalescing plus existing top-8 queue lookahead. In addition to dedicated-staging controls, stronger `total_slots` ordinary baselines retain all C+1 physical pages and receive directly into a replacement slot; they allocate no additional page and never read an in-flight slot in the sequential ledger. This avoids treating forced staging discard as strongest zero-cache behavior. Prefetch variants have 64/128 newly fetched pages per wave, charge every read and unused allocation, and use only current snapshots. This is **eager-completion request accounting**, not the historical asynchronous 64/128-outstanding scheduler; it cannot preserve that scheduler's issue/completion timing or predict its latency. Report it as an address-opportunity/cache control only.

Outputs retain every query/policy/capacity row, compulsory distinct demand pages, repeated requests, demand versus speculative reads, bytes, unused speculative evictions, cache occupancy and complete-query witnesses. Belady appears only for the frozen grouped demand stream: OPT(C) bounds the retained-cache contract; OPT(C+1) is the optimistic bound on the entire physical page budget, explicitly allowing staging retention/direct replacement. Its future knowledge is not supplied to an implementable baseline. Independent source review caught that mandatory insertion would be an invalid lower bound with staging. The corrected implementation may consume an incoming page without evicting a more valuable retained page and asserts that capacity-one A,B,A requires two reads. Negative capacities are rejected. A separate optimistic coverage set assumes *all earlier top-8 prediction pages were read and kept forever for free*. Any page outside that set is genuinely absent from those historical lookahead opportunities, independent of finite LRU eviction. This strengthens the scoped coverage diagnostic but is not a latency lower bound or proof against broader candidate pools.

**Still required before calling a C residual qualified:** native answer/trace revalidation on the frozen inputs; compare resident codes, AiSAQ-style neighbor-code acquisition, block-search full paid-payload scoring, and native asynchronous graph expansion as separate compatible families. They may change parents/visited state and cannot be judged merely by rearranging this frozen demand stream. Full-page drain plus equal cache is mandatory within each family. An actual improvement must charge extra score work, routing metadata, replicated payload and changed recall; no such result is claimed here.

### Fresh accounting results: ordinary retention largely closes repeat traffic

The table gives mean **complete 4 KiB page reads/query**, not latency or NAND senses. `Ordinary` is within-wave coalescing plus LRU using every physical slot. OPT uses the same total page count with future knowledge and is only the optimistic bound for that frozen demand order. Original vector ordering and dedicated-stage controls are retained in the full artifacts; neither plain LRU nor this finite policy set is called globally strongest.

| Total host page budget | Gorder ordinary | Gorder OPT | Porder ordinary | Porder OPT |
|---|---:|---:|---:|---:|
| 4 KiB | 913.9746 | 890.9590 | 907.5996 | 886.7041 |
| 68 KiB | 894.8389 | 792.4590 | 891.7002 | 796.3027 |
| 260 KiB | 851.2451 | 720.3994 | 853.6299 | 728.8027 |
| 1,028 KiB | 765.4961 | 702.3545 | 774.8730 | 714.4355 |
| 4,100 KiB | 702.4033 | 702.3545 | 714.4766 | 714.4355 |

Gorder's compulsory distinct pages average 702.3545/query; Porder's 714.4355. At 4,100 KiB, ordinary LRU exceeds these by only 0.0488/0.0410 pages per query. Thus the proposed repeated-page-traffic target is essentially removed by an ordinary charged host cache for this workload/budget. At 1,028 KiB, gaps of 63.1416/60.4375 pages remain to the optimistic bound, but future knowledge and arbitrary optimal admission do not supply a deployable policy; ordinary alternative cache/admission orders remain untested. Do not promote these gaps as novel HBF residuals.

At 1,028 KiB, Gorder's actual total accounting bytes across all 1,024 queries are 3,210,723,328 for ordinary coalesced LRU, versus 5,136,084,992 for eager-top8/64 and 5,473,705,984 for eager-top8/128. Prefetch shifts reads earlier and lowers demand-stage misses but adds traffic. The eager control also issues from the last saved wave's pre-distance snapshot and charges all those reads, including allocations still unused when the query ends; it does not use hindsight to suppress final-wave speculation. This ledger **cannot assess whether latency gains compensate**, and the eager read-per-wave controls must not be substituted for the historical bounded asynchronous prefetch policy. Their poor byte totals do not refute asynchronous prefetch.

### Fresh complete-query information-release witness, with narrow scope

Both layouts select the same first qualifying original query, **qid=3338, wave 2→3, next parent=58591**. Remote validation confirms node 58591 belongs to wave 2's current demands and is absent from the old top-8 queue; its just-computed distance can therefore change the next expansion. Nineteen Gorder pages and fifteen Porder pages needed next are absent even from the union of all prior demand pages and all earlier legal top-8 lookahead pages, granting those opportunities free infinite retention. The entire query, all earlier waves, snapshot queues/predictions, answers and witness page sets are saved in [witnesses.json](results/bc/bc-output-v1/witnesses.json); this is not a stitched two-wave synthetic example.

Across 67,169 transitions, 19,982 Gorder / 19,961 Porder transitions contain at least one such absent next-wave page. This is evidence of late targets relative to the **frozen top-8 address universe**, independent of LRU capacity. It is not proof that all graph information is unavailable: current-frontier adjacency, broader queues, neighbor PQ, page-mate scoring or a different legal search may expose/use information earlier. Therefore it is a reproducible diagnostic witness, **not yet the requested counterexample against the strongest compatible family**, and not a measured performance gain.

Run artifacts are [accounting.json](results/bc/bc-output-v1/accounting.json), [compact_summary.json](results/bc/bc-output-v1/compact_summary.json), [all per-query rows](results/bc/bc-output-v1/per_query.jsonl), and [run log](results/bc/bc-run-v1.log). Remote root is `cloudsys02.engr.uconn.edu:/home/kec23008/hbf-three-residuals-20261123-accounting/`. Source SHA is `1aea165c0c83a65ddadcc873f801f50316151b2fe8e008755b24b5f0065cb63d`; accounting SHA `5d1c4ec708a020b045343f375b4be1a60a9b2313c8d5a4269836f11f1245bbee`; per-query SHA `3b6886b4c6113ac8e25df90b88cbf70f88f69b043b83503f593e6b219264ddf6`. No timing simulation or native search rerun occurred.

## What earlier C results eliminate, and what they leave open

The reopened [HNSW report](../hnsw-prefetch/REPORT.md) reports that ordinary top-8 prefetch with the same 1 MiB host cache captured nearly all the practical page-overlap-ranking gain on its 1,024-query trace; the page-ranking paired interval crosses zero and tested two-hop heuristics lost on validation. This rejects promoting those tested heuristics inside that experiment, not all progress-aware layouts. Its old waiting times used uncalibrated sense/channel parameters and must not be revived as current device predictions.

The later [oracle-stop analysis](../hnsw-prefetch-oracle-stop-results/FINAL_ANALYSIS.md) explicitly did **not** close the whole direction: free-PQ retuning failed its high-concurrency capacity gate while future-target schedules retained modeled headroom. That future knowledge is nondeployable, and some GPU/control behavior remained idealized. It identifies coverage as an unresolved conditional question; it is neither a completed baseline defeat nor a calibrated maximum benefit. [HNSW_CAUSAL_SCOPE_CHECK.md](../ivf-shared-layout-2026-11-18/HNSW_CAUSAL_SCOPE_CHECK.md) correctly warns that the fixed-R IVF result does not transfer to a changing HNSW frontier.

The IVF [joint-objective experiment](../ivf-shared-layout-2026-11-18/JOINT_FIT_CONTROL_RESULTS.md) did not find a useful gain for its finite compound page/bank optimizer. The tiny fraction of retained physical changes and exposed cohort prevent a universal negative. [Bank learning-curve evidence](../ivf-shared-layout-2026-11-18/BANK_NESTED_SCALE_RESULTS.md) actually shows ordinary mapping improving with more training inside its old model. Neither supplies a C search-progress counterexample: these are all-ready rerank requests, not graph dependency waves.

## B: actionable real evidence and exact exclusions

1. **SIFT1M post-PQ shortlist expansion: bounded negative.** `anns-query-boundaries-2026-11-18/{RESULTS.md,audit.json,batch_demands.npz,raw-traces.tar.gz,prepare.py,batching.py,kernels.cpp}` retain real IVF1024/PQ16x8 traces and active output checks. Native indexed sparse was fastest in all 24 held-out/related-query cases; dense BLAS was 4.43–8.44× slower in ordinary cases. This rejects the tested dense shared **shortlist-refinement** path. It does not test regular compressed scans, GPU hardware, arbitrary related arrivals, or changed pruning. Original full data/index remain on `kexin-server:/home/kexin/anns-query-boundaries-20261118`; original input hashes are in `manifest.json`.

2. **BIGANN1B fixed 20k-candidate consumption: dense union already challenged.** `anns-distance-shapes-2026-11-19/{RESULTS.md,AUDIT_REPORT.md,bigann/manifest.json,bigann-main-v2/,bigann-union/,int8-tracegraph-v2/}` retain sources, actual outputs and audits. Matching first-batch dense-union versus dedicated DP4A graph spans were 6.593 ms versus 0.808 ms. This is an observed loss, not an arithmetic-only claim, but only for that batch/path. The 2.62 GB candidate vectors and 81.9 MB ID arrays are **not present locally**; the manifest binds source/native I/O provenance and expected hashes. Remote source root: `/home/kexin/native-anns-io-diagnosis-20261118/`, with raw cells on two recorded paths. Confirmation excludes first 128 kernel-tuning rows, but original ANN queries were historically exposed. Fixed candidates omit candidate generation and cannot prove the B pruning/scan tradeoff.

3. **T2I10M full-list scan: regular execution has a strong measured implementation.** `anns-smalln-pipeline-2026-11-20/t2i/{RESULTS.md,summary.json,confirm-source/,pipeline.json,control_summary.json}` and `anns-distance-shapes-2026-11-19/t2i/input_manifest.json` bind 2,048 queries, actual routes and complete top-10 outputs. Remote inputs: cloudsys `/home/kec23008/hbf-gpu-endtoend-2026-11-19/test2048.npz`, `/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin`; validation in `/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs/validation_queries.npz`. Tuned CUTLASS materially beats earlier grouped-cuBLAS defaults; two-stream partition controls do not beat unpartitioned execution in the tested set. These resident-index CPU-query→CPU-top10 measurements refute treating default library inefficiency as intrinsic. They do not compare a lower-byte pruning policy at the same quality/resource/SLO frontier, and the 8 GB raw corpus is itself resident-feasible under the old 32 GiB budget.

4. **Current 1B IVF ordinary pipeline: raw material mostly remote, not a ready C/B trace.** `ivf-shared-layout-2026-11-18/CURRENT_RUN.md` identifies four ordinary 6B/8B custom/cuVS serving results under `kexin-server:/home/kexin/ivf-shared-layout-2026-11-18/resident{6,8}/ordinary_serving_sample64_*`. Local files are compact summaries; no raw candidate NPZs, scores or detailed per-query traces were copied. Native producer times plus old modeled raw-service times exclude routing/transport/scoring/queueing and must not become E2E results. The [page-centric screen](../ivf-shared-layout-2026-11-18/PAGE_CENTRIC_COUNTEREXAMPLE_SCREEN.md) already identifies page-min as equivalent to vector ranking with page-budget stopping/coalescing under matched ties, and full paid-payload scoring as a control both sides can use.

## Minimal next gate, without changing the question

The completed C accounting separates within-wave duplicate traffic, finite-retention misses, and late targets relative to historical top-8 opportunities. At the 4,100 KiB host-page budget, stop promoting repeated-page traffic as the scoped mechanism target. Preserve qid3338 as a diagnostic candidate, then test stronger information/algorithm families before promoting a first-touch residual. Within-wave cache-hit-first or another ordinary ordering is also a legitimate stronger control if pursuing smaller cache budgets; current OPT is explicitly for the frozen grouped order.

For B, reuse the T2I routing/answers and native compressed alternatives only after recovering their exact matched input/configuration provenance. The required new comparison is coarse/regular versus stronger pruning under the **same workload and quality/resource budgets**, including producer and top-k cost. Do not splice the T2I dense-scan win with the BIGANN sparse-rerank loss into a counterexample. No further GPU run or device model has been authorized by this report.
