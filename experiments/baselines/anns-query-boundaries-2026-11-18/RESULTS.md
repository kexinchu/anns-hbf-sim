# Query-boundary pilots: results and decision

Executed on kexin-server, Intel i7-12650H, CPU only. SIFT1M, IVF1024/PQ16x8, seed1234; original learn/query/ground-truth files and index hashes in manifest.json. No original data modified. All full traces remain in /home/kexin/anns-query-boundaries-20261118; a local raw-traces.tar.gz preserves the query traces.

Decision: neither pilot supports implementing a new system mechanism now. This is a bounded negative screen, not evidence that all route/refinement feedback or pruning/batching designs are exhausted. In particular, complete Recast, RaBitQ-SSD, QBAT, CABANA and CoWalk implementations were not compared.

## A. Route/refinement feedback

256 real queries, split96 train/32 calibration/128 held-out. For every query, collect real routing and ADC results for nprobe8/16/32/64 and R32/64/128/256/512/1024, plus offline exact labels. A no-feedback ridge policy sees coarse distances and initial ADC statistics. A matched feedback policy also sees the exact distances of the first32 candidates from nprobe8. Initial scan is shared; exact pilot pages and any final pages not already read are charged. Inputs are available at the proposed decision point; future exact labels are not policy features.

All four hypothetical work-cost exchange rates and the static action surface are retained in feedback_summary.json. A hindsight per-query selector has substantial work-count headroom but uses actual recall to select an action: it is neither an online design nor proof that exact feedback unlocks that headroom.

At 256 scanned codes per page-cost unit, the two policies both pass the aggregate 95% held-out recall threshold. This configuration was selected exploratorily before the physical-read replay, not preregistered as the sole configuration.

| Policy | Recall@10 | Scanned codes/query | Physical pages/query | Mean native O_DIRECT read phase (ms) |
|---|---:|---:|---:|---:|
| Calibrated static, nprobe32/R128 | 0.9578125 | 32651.94 | 143.6797 | 2.17881 |
| Query-adaptive, no exact feedback | 0.9562500 | 30002.55 | 126.5156 | 1.97579 |
| Query-adaptive, 32-vector exact feedback | 0.9523438 | 29810.71 | 118.3438 | 2.09715 |

Feedback vs no-feedback: 6.459% fewer pages, but native read phase 6.143% slower. Query-paired bootstrap95% CI for read-time change: [+2.538%, +9.456%], 10000 resamples, each query first averaged over3 repetitions. Recall difference is -0.3906 percentage points, paired CI[-0.9375,+0.0781]. The feedback policy is not at identical recall. It saves only0.64% scanned codes in this configuration.

Physical measurement: 1152 query-policy-repetitions; real O_DIRECT; one raw file verified bitwise against the base data, with8-byte header and512-byte records. Pages spanning records are counted/read correctly. Depth32 configured, effective used-file depth16. Pilot completes before remaining requests. Pilot pages retained within query; no cross-query software cache. Policy order rotates per query/repetition. Native read timers include backend I/O scheduling, not NAND-only latency.

This measures only the I/O consequence of the chosen policies, not full online execution. Actual decision costs, pilot exact-score computation, ADC, and learning inference are excluded; do not claim end-to-end speedup or slowdown. The result is consistent with an extra feedback round offsetting fewer reads, but it does not independently isolate causality from request-size/extent differences.

Decision: STOP implementation of this specific pilot policy. Preserve the broader question as unproven: large hindsight work headroom is not evidence that this feedback signal is sufficient. Do not claim all strongest baselines have been defeated or all feedback approaches ruled out.

## B. Pruning versus shared batching

Real PQ top128/512 shortlists after nprobe8 define active query/vector pairs. Compare batches8/32, consecutive queries, centroid-grouped queries, and two deliberately related groups selected by nearest query embeddings from unused real queries. CPU core0, one thread, all base data resident, seven interleaved timing repetitions for each operator/case. No SSD latency is included.

Operators: native indexed sparse; NumPy gather/sparse; shared-gather vector-major sparse; shared-gather dense BLAS; blocked BLAS on active query groups. Gathering, compaction when needed, and selecting active output scores are included. Common already-produced candidate metadata is outside operator timing. Sparse native kernel uses -O3 -ffast-math -march=native; all active SIFT squared-L2 outputs are nevertheless verified bit-exact across methods.

There are16 ordinary held-out cases and8 related-query cases, plus16 development cases. Native indexed sparse is fastest in all24 held-out cases.

| Cases | Active-pair / unique-vector reuse | Dense BLAS / native sparse time |
|---|---:|---:|
| Ordinary and centroid-grouped | 1.000–1.028 | 4.43–8.44x |
| Related real query groups | 1.037–1.274 | 4.54–8.18x |

The natural shortlist overlap in these cases is too low to make dense shared computation competitive. A basic reuse-threshold selector fitted on development chooses a shared path on some related cases and loses; a fixed native sparse baseline already beats it. This is evidence against the proposed need for a new batching mechanism in these tested conditions, not evidence that dense/shared execution never wins.

Limits: this is post-PQ full-vector refinement, not progressive bit/dimension pruning within compressed scan kernels. No AMX hardware, no GPU, no observed correlated arrival workload, and no bandwidth-saturated serving test. Dense norm computation is per call and Python blocked execution has overhead; alternative operators are not claimed optimal. Related queries are selected from data, not synthesized, but grouping cost/arrival waiting is unmeasured and no serving-QPS claim is made.

Decision: STOP the shortlist-refinement batching mechanism on this workload. A distinct compressed-scan/progressive-pruning question would require different traces and baselines; these results cannot silently be presented as its falsification.

## Validation and artifacts

- audit.json: all1152 physical-read outputs match the offline selected-candidate labels; page counts match; repeated outputs identical.
- Twelve query/nprobe ADC checks against Faiss: top1024 overlap1.0; max score difference0.03125 due to float accumulation, below specified0.2 tolerance.
- All40 batch cases have exact active-score agreement across five methods; raw timings in batch_summary.json.
- feedback_surface.npz and feedback_choices.json preserve the full action surface and policy choices; selected_reads.npz preserves actual physical-read demands; batch_demands.npz preserves real query/candidate identities.
- prepare.py, feedback.py, batching.py, kernels.cpp, io_replay.py, audit.py are the executable sources. manifest.json and audit.json contain source/input/index/backend hashes. The original native I/O backend is at /home/kexin/anns-operation-screen-20261118/source/native_io.so.
- No claim of OSDI/VLDB novelty, end-to-end improvement, billion-scale applicability, or a universal negative follows from these pilots.
