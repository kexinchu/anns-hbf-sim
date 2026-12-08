# Query-conditioned geometry: first remote results

All training and evaluation here ran on cloudsys01, with up to eight threads for fitting and one thread per timing replay. Dataset: Deep10M, 96-dimensional fp32 raw vectors, 384 bytes/vector, capacity ten vectors per 4 KiB page; one shared single-copy layout with exactly one million pages. Training uses 4096 queries; validation and test each use 1024 independent queries. IVF4096/PQ12, nprobe64, rerank512 is fixed by root's validation selection.

The trained moment embedding realizes expected squared L2 score differences. It does not establish that moment agreement is optimal for threshold agreement. More importantly, balanced axis partitioning depends on feature basis. Root's independent code review requested an unscaled local eigenbasis control.

| Layout | Validation pages/query | Test pages/query | Test HBF full-output model, tR=2.72 us |
|---|---:|---:|---:|
| Original recursive geometry | 370.210 | 372.945 | 13.88046 us |
| Global query PCA, no scaling | 364.722 | not evaluated | not evaluated |
| Query metric | 359.555 | 362.429 | 13.72886 us |
| Local query eigenbasis, no scaling | **359.234** | **360.848** | **13.63157 us** |
| Radial | 404.199 | separate baseline agent | separate baseline agent |
| Conditional mean scalar only | 408.332 | not evaluated | not evaluated |

Local unscaled eigenbasis was frozen based on validation mean page count before evaluating test. The proposed metric did not beat that attribution control. Ordinary geometry to the frozen candidate saves 3.24% pages and 0.249 us, or 1.79% modeled HBF service. Partial-output service falls from 13.68263 to 13.44036 us. These are service-model results, not measured HBF or end-to-end latency. No normalization was applied to the score embedding. Each conditional query distribution uses training queries that probe the list; first and second moments shrink toward global moments with pseudocount64. The mean conditional query count is approximately64, so this is a heavily regularized setting.

## Shared oracle witness

After freezing the candidate, a separate oracle uses test candidate membership. Two million strict-improving capacity-preserving swaps minimize total query-page incidences. No vector duplicates are introduced, all ten-million vectors remain assigned once, and all one-million pages remain full. The complete query set shares one layout. This is a feasible clairvoyant witness, not an optimum or a deployable layout.

For PQ12/R512, the witness reduces test mean pages from 360.848 to173.109. The private-layout cardinality relaxation is52 pages/query. With unchanged modulo bank mapping its modeled full-output time is9.56345 us (partial9.38286 us). Shared-layout optimal cost lies below this feasible witness and above valid relaxed lower bounds; a private52-page construction is not proof a shared52-page layout exists.

For the stronger PQ24/R64 trace, a separate witness reduces56.1904 to20.3711 pages/query; the private cardinality lower bound is7. These traces must not be mixed with PQ12/R512 when computing oracle recovery. Bank fitting is being performed by the baseline agent with matched controls; recovery versus strongest geometry+bank is therefore pending.

Remote evidence under `/home/kec23008/ivf-shared-layout-2026-11-18`: `metric_validation.json`, `metric_validation_perquery.npz`, `metric_validation_timing.json`, `metric_test_timing.json`, `metric_frozen/frozen_hashes.txt`, `oracle_layouts/testfit_shared.json`, and `oracle_layouts/testfit_shared_pq24r64.json`. Source mirror is in this directory's `baseline/query_metric_layout.py`, `validate_query_metric.py`, and `shared_oracle_swaps.py`.

## System implication

The conditional metric is not currently a standalone design contribution. Existing query-aware PQ and graph layout work already make workload adaptation unsurprising: [OOD-DiskANN](https://arxiv.org/html/2211.12850) and [LIRA](https://arxiv.org/html/2503.23409) provide relevant precedent for query-aware compression/routing, while FusionANNS and HyperPage directly motivate page grouping baselines.

A future HBF design needs an additional measured residual. RaBitQ-SSD already pipelines prefix scanning, full-distance completion and threshold-aware request admission. At 1–2.72 us sense times, host feedback can arrive too late to cancel already issued reads. Instrument admission/cancellation/heap update timestamps and bank occupancy before claiming a device-local controller helps. A fixed-ready replay can establish page and contention reductions, but cannot establish dynamic threshold benefits or bank-cache reuse across genuine release dependencies.

## Completed bank controls and recovery

Corrected bank mappings preserve original bank slot quotas and untouched-page striping. The trained geometry mapping and validation-selected random mappings lose to original striping on validation, so the strongest compatible baseline remains original recursive geometry. The candidate's trained mapping also loses (14.42760 vs13.62019 us validation full-output) and is rejected before test. Original striping is retained for the learned candidate.

Test-informed shared oracle bank placement gives:

| Candidate policy | Baseline full | Learned full | Oracle witness full | Relaxed lower bound full | Recovered oracle improvement |
|---|---:|---:|---:|---:|---:|
| PQ12/R512 | 13.880458 | 13.631573 | 5.040448 | 3.402667 | 2.375%–2.815% |
| PQ24/R64 | 6.228896 | 6.158677 | 3.233802 | 2.890667 | 2.103%–2.344% |

All times are microseconds of modeled service at tR=2.72. Partial-output recovery is2.318%–2.387% (R512) and2.211%–2.292% (R64). With baseline B, candidate C, feasible oracle witness W and valid lower bound L, the interval is (B-C)/(B-L) through (B-C)/(B-W). For full output, L=tR+ceil(ceil(R/10)/16)*4096/24000; for partial output L=tR+R*384/(16*24000). These lower bounds relax shared-layout constraints and other scheduling costs; they do not assert a realizable private or shared optimum. See `metric_results/metric_recovery_geometry_reference.json`; its original pending-status field predates completed bank validation, which confirmed the same geometry reference.

Two material scope limits: the replay's outstanding32 limit is **per channel**, not a global32 request window. The official RaBitQ raw build pads Deep96 to128 dimensions, producing512-byte records and eight vectors/page; this compact384-byte/ten-vector experiment is not a measurement of that physical representation. Official transfer requires matching the padded layout and queue model. The measured CPU/GPU front-end envelopes supplied by the data agent are hundreds to thousands of microseconds, so the extra0.249 us modeled gain over geometry cannot support a substantial end-to-end benefit.
