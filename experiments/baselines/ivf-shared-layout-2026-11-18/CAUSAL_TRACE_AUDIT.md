# Independent causal-trace semantic audit

2026-11-18. Reviewed `patch_causal_trace.py` as source only. SSH to cloudsys01 failed DNS resolution in this reviewer session. I inspected the pinned upstream source through the web; the remote patched build, driver invocation and output have not been independently verified. No local experiment or numerical analysis ran.

Source-context follow-up: root copied the actual source files to `/tmp/rabitq_causal_review/{querying.cpp,ivf_ssd_boundary_qd_ms_common.tpp}`; I read them. Explicit nprobes skips `get_nprobes`, the driver has no warmup on that path, `test_round` defaults to one, and its timed batch call passes `query.data()` directly. The batch loop maps row i to `queries + i * dim_`. With root's reported fresh process, CLI threads=1, OMP_NUM_THREADS=1, sole nprobes=32 and unique prefix, first traced call ordinals 0–15 map to input query-file rows 0–15. Mapping to original public-dataset indices still requires the split manifest. This approves the requested paired raw-distance extraction for these input rows, with that manifest retained.

The copied patched source also confirms kind 1 uses the same current page and original ID as the actual candidate insertion, and kinds 4/5 are in the raw-storage branch. Inner `stats.total_us` is captured before trace output. The outer driver timer encloses `batch_search`, so its QPS/wall includes trace file dumping: this is confirmed, not merely possible. Actual output and build hashes remain root-owned verification.

**Verdict: useful bounded ordinal diagnostic, not a timing trace or a counterfactual execution simulator.** The patch is appropriately explicit about scan ordinals. It can expose which already-computed information preceded a decision in the instrumented run. It cannot establish HBF latency savings, cancellation deadlines, actual device readiness, or an unchanged uninstrumented schedule.

## Event semantics

| Kind | What the patch records | Interpretation limit |
|---|---|---|
| 1 | Record ID, page, prefix lower bound, estimate and current threshold immediately before the scan-time prune comparison | A scored record, including ones about to be pruned; not necessarily a page candidate or a pending read. The ID/page association must be checked against the exact patched source. |
| 6 | Page candidate and its lower bound before insertion into the submit-candidate pool | Logical page admission to the pending pool. No timestamp, full membership, probe ID, or candidate count is included; `tau=0` is a placeholder, not the live threshold. |
| 2 | Page and bound after backend staging succeeds, before the software slot is marked in-flight | Staged request, not a per-request irrevocable device submission or sense. |
| 3 | Page, bound and current heap threshold at entry to distance processing | Completion being consumed by the search; not hardware completion time and not necessarily the moment a poll first observed completion. |
| 4 | Raw full distance for a candidate that reaches raw scoring | Excludes candidates dropped by the completion-time bound check. It is not every record in the page. |
| 5 | Heap threshold after a raw candidate insertion | Heap update observation; insertion can leave the top-k threshold unchanged. |

The [pinned upstream implementation](https://raw.githubusercontent.com/VectorDB-NTU/RaBitQ-SSD/d789340e65be58806c502ddd1be6c19c9dc4805f/rabitqlib/index/ivf/ivf_ssd_boundary_qd_ms_common.tpp) stages several requests before `io_batch.submit()`, has an OpenMP dynamic query loop, and accounts total query time before returning buffers. The first matching full-distance branch is raw storage; later branches use estimates/refinement. These upstream facts support the labels above, but do not prove the remote patched binary or benchmark invocation matches the inspected source.

## Query identity and trace completeness

`query_id` is a thread-local call ordinal. It is not the benchmark's query-row ID. With exactly one worker, one fresh process, a single ordered query loop and no previous warmup/search invocation, IDs 0–15 can map to input rows 0–15. The driver must confirm all of those conditions. Repeated nprobe sweeps in the same process consume the counter; later configurations may produce no files. Multiple workers have independent counters and collide on filenames. Separate processes/configurations sharing a prefix also overwrite files. Record the exact input hash, row mapping, nprobe/QD, raw representation, thread count, process invocation and unique prefix in the run manifest.

`RABITQ_CAUSAL_LIMIT=16` limits traced query calls, not executed queries, bytes, event count or work. `reserve(1048576)` is a reservation, not a hard cap: the vector can grow. Its persistent capacity is additional diagnostic memory, and growth inside the query incurs allocation. Runs must not claim production memory equivalence.

Patch substitutions check occurrence counts and fail on source drift, which is useful. They are not transactional: document the final patched hash and successful build, and do not rerun blindly on an already patched tree. The patch writes only after all replacement checks, reducing partial-file mutation risk. Preserve the original binary/source hash and isolated build path as planned.

Kinds 4/5 deliberately patch only the first of two matching full-distance sites. The trace therefore requires `ssd_store=Raw`; prefix-only and extra-bit runs would have incomplete scoring/threshold histories. A same-source check of all heap insertion sites is required before assuming kind 5 covers every threshold change. Include final result IDs and the final heap threshold in accompanying diagnostics, since an insertion history alone does not certify quality.

## Timing and perturbation

The event index establishes observed program order; `batch` establishes scan ordinal. Several completions and heap updates may share a batch value. Drain work can occur without any further batch increment. Neither a batch difference nor the number of event rows is elapsed time.

Reservation precedes the inner query timer, and dump insertion follows the upstream inner timing account. However each push executes inside the search loop and changes CPU/cache/memory behavior. Slower scanning can make SSD completions visible earlier in scan ordinal, tighten thresholds sooner, and change later pruning, pages, and output ties. Omitting clock reads and dumping after the timer reduce overhead but do not remove this causal perturbation. Outer benchmark timing may include file output; later queries may see changed cache/I/O conditions.

Treat reported native latency from this binary as diagnostic only. Compare traced and original runs on final tie-aware quality and aggregate request/scoring counts to characterize perturbation; equality would still not certify identical internal ordering. Keep original timing measurements authoritative for the original implementation.

## Submission and completion groups

Do not label a run of kind-2 events as distinct device admissions separated by opportunities for feedback. They belong to software staging and may be submitted together. Current rows lack submit-group boundaries, backend acceptance counts, cancellation events and device sense commitment. They also lack poll/reap-group boundaries. A kind-3 row marks scoring entry after completion delivery; the device could have finished substantially earlier.

For a stronger ordinal audit, add a submit-group ID plus begin/end/return status and a reap-group ID in a future isolated patch. This would establish host-visible groups, still not physical sense times. Check the backend's handling of partial submissions before translating staged counts to accepted requests. Do not infer a global outstanding count from kind 2 minus kind 3: staged work and completed-but-unprocessed work are different states.

## Legal and illegal counterfactuals

Legal descriptive diagnostics include: count bound values already available before a given recorded heap update; compare a record's bound with the threshold that was actually available at its event; identify pending pages whose recorded bound would fail a later observed threshold; and report staged pages whose scored members ultimately fail the threshold. Label these as observations or hindsight classifications of this instrumented execution. Missing pending-drop events and incomplete page membership limit attribution of why a ready page was never staged.

A final threshold can classify static bound survivors offline, but it is future information. Such a count is an oracle diagnostic, not a deployable admission policy or guaranteed read lower bound. Prefix bounds are approximate/probabilistic; `lower > final_tau` is not a deterministic exclusion certificate for the true nearest neighbors.

Reordering requests changes which exact results and thresholds become available. Replaying the recorded threshold sequence unchanged under a different order is generally illegal. Computing earlier raw distances requires actually reading and scoring those records at charged cost. Events 4/5 omit completion-pruned records and unseen pages, so the trace cannot supply all counterfactual distances. Removing a staged request may remove the very threshold update used to justify removing subsequent requests. Preserve that dependency or perform a fresh execution with the legal policy.

All-ready static controls are legitimate only if the actual prefix producer computes the complete bound set before admission and that scan/sort/delay cost is paid. Scan ordinals from an overlapped run do not prove this alternative is faster. No event supports cancellation after an HBF sense has committed, and no device-local advantage follows without calibrated compute and feedback delays.

## Revised interpretation of the T2I bank result

Coordinator reports geometry with trained bank mapping 20.919177 us versus striped geometry 21.914833 us; trained metric mapping reaches 20.606396 us, leaving 0.312781 us incremental packing benefit. These are reported model outputs, not independently rerun here. The finding is a positive counterexample to a blanket claim that learned bank maps never generalize. It supports separating page composition from physical-bank contention: the stated unchanged cache-miss count means bank benefit is not fewer misses. Verify capacity quotas, untouched-page treatment, train-only fitting, validation selection, model definition and independent query provenance before generalizing. It does not establish a bank-cache reuse mechanism or a consequential native end-to-end win, and does not raise the current design score by itself.

Design reviewer follow-up reports independent bank capacity/unseen-identity checks passed and about 97% training page coverage. This strengthens the coverage-dependent generalization explanation, while ordinary geometry with the same fitter remains the correct compatible baseline. The extra metric-packing gain cannot be credited with the whole bank-remapping gain.

## Acceptance gate for interpreting the first traces

Require patched-source and binary hashes; successful build; verified single-thread query mapping; unique trace prefix and immutable input/config manifest; raw-storage branch confirmation; complete files with row-size/schema provenance; final IDs and tie-aware quality; aggregate original-versus-traced counts; and explicit staged/observed labels. These are diagnostic checks, not permission gates. Until satisfied, use the traces only to inspect source-level event behavior. Even after they pass, no virtual HBF performance claim follows from these ordinal records.
