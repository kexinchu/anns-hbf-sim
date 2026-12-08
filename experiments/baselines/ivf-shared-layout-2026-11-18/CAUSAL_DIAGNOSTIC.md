# Ordinal feedback diagnostic

An isolated RaBitQ-SSD checkout at the pinned commit exports sixteen validation query rows under single-thread, nprobe32, alpha1, QD16 execution. The original binary hash passed verification. The driver/source mapping was independently reviewed in CAUSAL_TRACE_AUDIT.md. Events contain scan ordinals, not clocks. Candidate bounds are captured before memory pruning; staged requests, observed completions, raw scores, threshold changes and ready pages are recorded. Raw data and detailed traces stay remote.

The analyzer checks unique scanned IDs, unique staged pages, ready→staged→observed-completion order, matching stages/completions, monotone thresholds, and absence of submitted pages whose existing bound already exceeds the current threshold. It computes FP64 distances for every scanned record, including records pruned in memory. A page containing a record at or below the exact scanned-set top10 threshold is conservatively labeled needed-or-tied. This is not full-corpus ground truth.

Mean counts over these16 diagnostic queries:

| Staged-page category | Pages |
|---|---:|
| Contains needed-or-tied scanned-set result |9.875|
| Existing bound excludes before staging |0|
| Threshold first excludes after staging but before observed completion |1.4375|
| Threshold first excludes after observed completion |69.375|
| Existing bound never excludes, even at final native threshold |450.3125|
| Total staged pages |531|

The existing policy also avoids196.25 ready pages per query. Those are baseline savings, not opportunity for a proposed mechanism.

Independent review requested replacing the final native threshold with the exact scanned-set top10 threshold as an additional hindsight control. It leaves450.3125 irrelevant staged pages unexcluded and excludes70.8125; none of the native-never-excludes pages becomes excludable. Thus a loose final native threshold does not explain that category in these16 traces. This still does not certify unavoidable reads under other bounds or schedules.

The large bound-never-excludes category motivates comparing stronger precision, sparse external refinement and dense stronger-code streaming. It does not prove an optimal scheduler cannot improve, that every page is unnecessary under all recall semantics, or that a new bound is deployable. The stage/completion categories cannot reveal HBF sense commitment or cancelability. Final-threshold knowledge is hindsight, not legal online information.

Instrumentation changes the native execution: vector appends and extra branches affect when I/O feedback is observed, even without inner-loop clock reads. The diagnostic aggregate candidate count differs from the original run. Its QPS also includes file output outside the inner query timer. Do not use these timings or counts as unperturbed hardware measurements or replay them as a fixed timing schedule.

Next controls: validation-tune the published drain-alpha parameter as well as QD; evaluate actual coarse-prefix→strong-code→raw and dense-code paths under the same quality/memory budget. Only then inspect whether any concrete residual remains beyond priority coalescing, density selection and feedback-paced refill.

Remote evidence: causal_trace/analysis.json, causal_trace/qd16.*.bin, causal_trace/diagnostic*.csv, causal_original_binary.sha256. Local source: patch_causal_trace.py and analyze_causal_trace.py. Detailed per-query distances are not copied locally.
