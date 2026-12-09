# Independent graph evidence audit

**All 18 saved GPU runs and CPU4096 functional-quality checks pass the completed output/source/budget/phase-clock audit.** The three dedicated detailed traces also pass the independent request/accounting checker; final profiler evidence is reported below.

`review_evidence.py` reads saved artifacts only and updates `REVIEW.json`. It rejects any change to an already-audited summary, so later synchronization adds evidence without silently replacing completed records. No GPU/search job is executed.

## Completed checks

For the nine main 128-query GPU runs (A/B/C, three timing repetitions each), and separately all nine controls/trace/profile captures at their recorded query counts: independently recomputed recall against hash-matched GT-v3; checked IDs, uniqueness, finite/sorted distances, answer hashes, full query coverage, formal-v5 source hashes, HBF capacity and total logical budget. All phase IDs are unique and contiguous. Reconstructing both model clocks from every CUDA-event phase and every read barrier exactly reproduces their reported final clocks. Delivered bytes reconcile between all barriers and model/window summaries. Address knowledge, cache classification, and submission remain ordered; explicit address-known phase labels match their producer timestamps.

The actual GPU cache/source lifecycle was reviewed separately: training32 warmup, invalidate and synchronize, then new cold model; actual received GPU payload retained between evaluation windows. CuPy and native allocations share the RMM limiter; receiver and CPU-resident logical metadata are separately charged. Later windows are evaluation-warmed and contain different queries, not a paired cache experiment.

| Organization, per 128 queries | Recall | Median GPU phase envelopes | P3 read-completion path | Delivered bytes | Sense-activation bytes |
|---|---:|---:|---:|---:|---:|
| A | .97187500 | 10,277.418 ms | 4.235444 ms | 2,276,984,064 | 2,325,000,192 |
| B | .97734375 | 75,713.406 ms | 17.083811 ms | 4,480,887,488 | 6,886,473,728 |
| C | .97421875 | 31,929.148 ms | 26.624514 ms | 543,145,792 | 7,924,047,872 |

GPU stage values are medians across three 128-query passes, not per-window means. P3 read-path values agree across repetitions. Maximum conservative budgets, including warmup, are 4,231,698,688 B / 6,315,279,808 B / 6,077,785,152 B for A/B/C, below 8 GiB. B/C direct-address complete code/adj cache occupies 5,182,320,640 B. There are 128 independent quality queries per organization, not 384.

## Independent CPU/GPU output comparison

`review_crossbackend.py` recomputes CPU4096 metrics, independently repeats the 5000-draw bootstrap with the recorded seed, and compares actual saved GPU128 arrays to the corresponding CPU4096 slice. Results are in `REVIEW_CPU.json` and `review-cpu-command.log`.

For B and C, **all three measured GPU128 passes exactly match the CPU ordered top-10 IDs for every query/rank**. Distances are not bitwise identical; their maximum absolute difference is 3.5762787e-7, within the explicit 2e-6 relative/absolute tolerance. This is direct array comparison, not equality of aggregate recall.

| CPU functional evaluation only | Queries | Recall | Recomputed bootstrap 95% interval |
|---|---:|---:|---:|
| B | 4096 | .97751465 | [.97536621, .97954102] |
| C, width4 | 4096 | .97421875 | [.97189941, .97646484] |
| C, width16 control | 4096 | .97475586 | [.97243652, .97695313] |

CPU source provenance is explicitly **reconstructed from the loaded pre-A-change source**, whose SHA matches the preceding smoke records; it is not a newly claimed immutable snapshot captured at launch. B/C paths are reported unchanged by those later A-only changes. CPU outputs/quality and GPU128 agreement are independently verified here; no CPU timing is substituted for GPU4096 throughput.

A formal128 has independent GT-based recall, ID/distance validity, source, budget and clock checks. Its bounded algorithm-path correctness evidence is `cache-smoke-A32-p1408-v2/independent-output-audit.json`: training q0 CPU search using the actual GPU-selected 1408-region route reports identical ordered top-10. I verified the saved audit/source hashes, GPU32 output/route shapes and valid unique route IDs; the CPU q0 replay was recorded by that earlier audit, not rerun during this review. That smoke also reports maximum final FP32-versus-direct-FP64 error 2.3815341e-7 on its 32 queries. This is not a claim that all 128 A queries or 4096 A queries were independently replayed on CPU.

## Interpretation boundaries

C delivers fewer bytes but activates more 4 KiB sense bytes in these saved traces under the stated P3 model. That is a conditional model observation, not measured HBF behavior. The read-completion path includes sense/Core/link/local writes/queueing rather than pure media service.

GPU phase envelopes contain the current CuPy/frontier implementation and host launch gaps. B/C rep0 have 149,112/179,902 measured phases for just 128 queries. Their large costs do not establish an intrinsic graph/GPU bottleneck and cannot justify extrapolating media fractions to a tuned native implementation. Native resident CAGRA is a necessary comparison. The conditional completion clock excludes functional PCIe and simulator harness costs and is not real end-to-end throughput.

Main-run `full_event_scope` is null. Complete stage/barrier timelines were checked for those runs. Separately, the three trace32 captures have now passed detailed per-request checks; this does not extend detailed trace coverage to every main-run query. GPU128 and CPU4096 functional quality evidence remain separate. Repeated timing passes do not multiply the independent quality sample size. No cross-window raw-vector cache or strongest asynchronous implementation is present.


## Completed detailed traces and final diagnostics

`review_traces.py` independently streams all events in A/B/C trace32 for both L3/P3. All 4,492,878 modeled request instances drain, with valid known/submit/parent ordering, service-time charges, Core/link/local-write nonoverlap and receiver occupancy/release. P3 request counts are 449,660 / 1,213,605 / 583,174; peak charged receivers are 12,288 / 12,288 / 6,144 B. Byte totals reconcile to each trace32 summary. `REVIEW_TRACES.json` stores counts; these captures cover q4608:4640 only. The originating graph agent additionally ran the independent bank/buffer/reference/eviction lifecycle checker; its saved `event-lifecycle-audit.json` passes for all six model cases. My checker independently covers service/accounting/receiver rules; it does not claim to independently duplicate every bank-policy rule. Trace32 final IDs/distances also equal the main run's corresponding first32 exactly.

The remaining C-width16 GPU128 control directly matches the corresponding CPU4096 ordered top-10 slice; distance tolerance remains 2e-6. Separately, the saved direct-FP64 audit covers all 18 GPU captures with maximum final-distance error 2.64683575e-7. I independently verified its saved output-file hashes; the full-corpus FP64 reads were performed by the originating agent. A formal q4608/q4609 now have recorded CPU searches using their actual GPU-generated routes, both reproducing ordered top-10. Those two route checks do not establish full CPU replay for all128 A queries.

`review_profiles_final.py` independently sweeps all four raw SQLite captures and attributes kernels through CUDA runtime correlation IDs. All recorded kernels have matching runtime launches and lie completely within their enclosing `GRAPH_COMPUTE:` intervals; there is no truncated-tail issue for these graph captures. This differs from the separately documented custom-IVF NVTX scope.

| Diagnostic first32 | Full attributed kernel union | GPU event envelopes | Profiled/unprofiled event ratio |
|---|---:|---:|---:|
| A | 1008.646184 ms | 3257.170206 ms | 1.2819× |
| B | 2497.031865 ms | 25262.341288 ms | 1.2794× |
| C | 948.946312 ms | 10326.531200 ms | 1.2992× |
| Cw16 | 294.000239 ms | 3143.943554 ms | 1.3247× |

Profiled final IDs/distances match the corresponding unprofiled first32 exactly. The approximately 28–32% timing perturbation prevents treating captured NVTX-minus-kernel gaps as directly removable unprofiled CPU launch time. Kernel interval union is device-active wall coverage, not SM utilization or a lower bound on a different optimized implementation. The large phase counts and many small kernels support a prototype launch/control overhead concern, not an intrinsic graph-algorithm bottleneck. GPU-only profiler data cannot validate HBF service timing.

The full suite isolation log has 3927 finite samples, at most 1 compute context, and a zero exit status. `REVIEW_PROFILES.json` preserves raw SQLite hashes, process/stream scope, interval/correlation results, recorded direct-distance evidence and the isolation sample count. All requested saved-evidence checks are complete; there is no outstanding artifact blocker. Untested resource budgets, full-page drains, cross-window raw caching and stronger asynchronous implementations remain applicability limits, not failed checks.
