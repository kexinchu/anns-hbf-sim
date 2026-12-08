# Independent native IVF-PQ evidence review

**The newly completed 24 windows pass the independent saved-artifact audit.** This adds the native resident-code baseline to the previously reviewed custom IVF A/B/C comparison. `review_native.py`, its command log and `NATIVE_REVIEW.json` preserve the checks. No GPU/search job was run by this review.

All final ordered top-10 IDs **and FP32 distances** in both L3/P3 modes and all three repetitions match the corresponding saved native functional outputs exactly. They also match custom A's corresponding formal output exactly. Recall recomputed against hash-matched GT-v3 is .96953125 on the 128 distinct queries; 768 query executions do not constitute 768 independent quality samples. Every candidate/final ID is valid, final IDs unique, distances finite/sorted, and final IDs belong to the actual candidate array.

Candidate arrays are not identical: ordering changes and ten query-execution candidate-set differences occur at q4671/q4699. The preserved failure of an overstrong candidate-equality assertion is appropriate. The saved CPU FP64 ADC audit reports identical scores for all swapped boundary IDs. This review independently verifies the ten records correspond to the actual changed-query occurrences and that their saved score spreads are zero; it does not rerun the full remote codebook computation. Final output equality is directly recomputed here.

| Per 128 queries | Median GPU event phase envelopes | Median modeled read-completion path | Peak charged memory |
|---|---:|---:|---:|
| L3 | 1308.639 ms | .179132 ms | 2,207,079,408 B |
| P3 | 1304.039 ms | 3.126216 ms | 2,207,079,408 B |

Loaded native/helper/kernel/model hashes and the GT hash match their recorded configuration. Each window's conditional clock equals the GPU event envelopes plus the sum of explicit read-completion paths, allowing at most 33 ps of recorded-float versus per-stage integer rounding. `model.now_ps` is the last read completion, whereas the outer clock additionally includes the last GPU rerank; this is intentional, not a missing stage. Query addresses for each B32 batch become known together after native search, and per-query later submissions retain that original known time. Their serial submission is an implementation choice, not newly inferred data dependence.

The two complete first-window traces each cover 65,536 requests and 134,217,728 delivered bytes, with all requests visible and released, valid service durations and no link/local-write overlap; maximum observed charged receiver occupancy is 6,144 B. This is a trace32 check, not a detailed trace for all 768 executions. All 24 windows retain read-phase IDs/range hashes, timings and aggregate counters. The raw payload is loaded into GPU storage only after its modeled barrier and real rerank consumes that payload.

The native index remains resident under the common 8 GiB limiter. Search and the identical raw-rerank/packed-key sort helper receive training-only warmup. Each repetition recreates a cold model, keeps its bank state between windows, and has no cross-window raw-vector cache. The 64 MiB receiver reserve is charged in addition to measured RMM allocations. The sampled isolation log has 93 samples, at most one compute context, and exit code zero; finite samples cannot rule out all intersample work.

These timings remain A6000 GPU **event envelopes** plus an uncalibrated 3 TB/s HBF condition, not pure kernel timing, physical HBF measurement or real end-to-end throughput. Functional H2D/D2H and simulator harness time are separately recorded and excluded. P3 read-completion paths include sense/Core/link/local-write/queueing. The modest native improvement over custom A does not establish that all IVF computation costs disappear with native kernels; stronger asynchronous/raw-cache implementations and other memory budgets remain untested.
