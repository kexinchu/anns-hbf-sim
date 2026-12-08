# Final offline profile and selection audit

This step reads existing artifacts only. It does not execute ANNS, read the NVMe graph, change root's frozen protocol, or expand the baseline implementation.

## Profile analysis entry point

```sh
python3 pagesearch/analyze_page_profile.py \
 --case-dir /path/to/selected32query-instrumented-case \
 --output /path/to/NEW-analysis-directory
```

For a cached case whose recorded absolute artifact path is unavailable locally, add `--page-offsets /path/to/the/exact/page_offsets.bin`. Its complete SHA256 must match the frozen metadata embedded in that case's `summary.json`; the selected prefix length comes from `case.json`. Actual query-level physical submission, completion, hit and nonempty-miss-batch counters must reconcile with inferred per-wave membership. The script fails on mismatches rather than quietly substituting a model.

Optional `--timing-case-dir PATH` compares result IDs/distances and concrete search/cache/binary settings against a timing arm. Different query counts require explicit `--timing-prefix`; this permits the first32 result rows only after root has verified that the profile cohort is the corresponding timing-input prefix. Without that flag, mismatched cohorts fail. No answer mismatch is silently tolerated.

Outputs: `per_wave.csv`, `per_query.csv`, `summary.json`, input/script hashes, actual profile recall, settings and output-parity status. A new output directory is required, preserving prior analyses.

### Accounting rules

- Group by `(query_local_id, io_wave)`. All copied per-page timestamps in that group must be identical. Count every request row for bytes, even if an address repeats; use one copy of the timestamps for duration. Unique addresses are a separate statistic.
- `submit = submit_end - submit_begin`; includes cache lookups/copies and miss-vector preparation as well as `io_submit` where present.
- `post_submit_compute = compute_end - submit_end`; this is host elapsed time for previous-page mate/cache-node work before the wait. It is not measured CPU-on-core time. The subset of these intervals in waves with misses is named **potential overlap**, because device completion timestamps are unavailable.
- **`wait = wait_end - compute_end`**, exactly once per wave. It is not `wait_end - submit_begin`. For all-hit waves, the residual get-events call overhead is separate from miss-wave waits. Neither is isolated NVMe device service; syscall, queueing and scheduling remain included.
- Physical bytes derive from missing pages in the exact static cache prefix and are reconciled against actual submitted/completed counters. Logical `n_4k` includes RAM hits. Physical nonempty waves count batches containing misses; neither logical nor physical wave count is a full semantic dependency DAG.
- Sequential wave intervals may be summed within one query. Queries overlap, so summing query intervals does not reconstruct batch wall time.

**First-I/O navigation time is unmeasured.** The final source stores a local `bc_begin` for `wrapper_us`, but does not export an absolute query-begin timestamp. The profile metadata contains search/navigation configuration and durations, not a compatible query origin. The first submit's absolute timestamp is insufficient. `wrapper_us - sum(unique wave spans)` includes initial setup/navigation, gaps between waves, cached-only loops, tail sorting/top-k, return overhead and host scheduling. The script reports this as an unclassified remainder, never as navigation or CPU service time. It also reports between-recorded-wave gaps separately.

Coverage remains the selected32 queries. Full-cohort byte counters can come from the ordinary timing run, but the32-query phase breakdown is diagnostic, not an automatically representative full1024-query decomposition. Physical NAND senses, bank balance, GPU behavior and kernel/device service decomposition are not available here.

### Validation already performed offline

- One complete real earlier Octopus32-query profile:424 unique waves; logical331008B/query; no software-page-cache physical inference331008B/query. Unique-wave wait mean1589.985625us. This is an old diagnostic case, **not selected final performance**. Its older CSV lacks separate physical completion counters, and the analysis labels that limitation.
- A synthetic accounting fixture deliberately places three pages with copied timestamps in one wave, followed by an all-hit wave and an I/O-free query. The correct mean wait is20.5us; counting page copies would incorrectly produce60.5us. The test also verifies all-hit overhead separation, zero-I/O query retention, and refusal of a completion-counter mismatch. These are code-accounting tests, not ANNS measurements.

Reproduce the accounting test with `python3 pagesearch/check_profile_analysis.py`.

## Review of frozen SELECTION_PROTOCOL.md

The protocol is substantially sound: tune/test separation; admission margins stated without claiming a guarantee; no interpolation or test retuning; per-cell budget/quality eligibility; five shuffled final blocks; exact source/configuration identity; separate profile arms; and explicit limits on B/C/HBF inference. Two last issues need an explicit operational decision before final selection/results.

1. **Candidate pruning must survive the observed device epochs.** The current phrase “take the two best measured qualifying configurations” can select from incomparable periods. Root already observed roughly2.5x variation for identical old/new cache0 controls. Retesting only the global top2 could permanently discard later-measured node/page-cache or navigator allocations because their whole epoch was slower. Before pruning to final top2, compare the credible qualifying contenders from each allocation/implementation family or time epoch in a common contemporaneous stage. Preserve plausible byte/resource Pareto alternatives until that stage. Use the cache0 controls to identify drift; do not divide old QPS by a control ratio and manufacture corrected results, because different designs may respond differently to device state.
2. **Define the10% decision and contamination handling before looking at test results.** Five shuffled blocks support within-block paired speedup ratios; ratios of independently pooled medians conceal block drift. Report the five paired ratios as well as QPS values. Predeclare what is sufficient evidence for the10% practical threshold and what makes a block contaminated/inconclusive. A conservative decision can require the uncertainty interval for the paired effect to clear the10% threshold; if five blocks cannot resolve it, the protocol already permits “inconclusive.” Avoid choosing a significance rule or selectively discarding losing runs afterward. If a control/telemetry criterion invalidates a block, retain and flag the whole affected block and rerun the block, not just an inconvenient configuration.

No new kernel/controller work is needed for these two corrections. They are selection and analysis safeguards. If root has already restricted the final candidate screen to one shared stable period and frozen the paired decision rule elsewhere, reference that artifact explicitly rather than changing the protocol unnecessarily.

Other points to retain in the final analysis:

- “Same recall” here means the same required recall floor, with actual achieved recall shown. Different overshoots are not numerically identical quality. Eligibility is evaluated independently for .95/.99 and256/512MiB; a failed target stays failed, without test-based parameter repair.
- Keep the source-fixed unique-topK versions separate from invalid native outputs. Old invalid timings cannot be paired with newly repaired IDs. Freeze binary, node/page ranking, training lineage, and requested/actual capacity hashes with the selected config.
- Warmup512 and static cache preload define a loaded-index warm protocol; they do not prove a cold SSD or steady-state device. Common cooperative locking excludes our own overlap, not external host activity. Device drift's cause remains unresolved until independently measured.
- Preserve actual whole-process serving RSS and the separate construction record. Do not exclude a legal family solely for in-process training memory if an equivalent frozen construction artifact would make it feasible; disclose any remaining gap.
- Final timing/profile output identity is necessary before combining phase breakdown and throughput. For page-cache arms, use **physical submitted bytes**, while retaining logical demand and cache-hit counts. Do not interpret unchanged native wave counts as unchanged physical dependencies.

These checks can support stopping the earlier weak top-8/controller argument within this workload. They cannot prove global optimality, universal B/C exhaustion, or an HBF bottleneck.

### Parent's accepted selection correction

After this audit, root committed to retaining compatible branch representatives before a common-epoch three-round screen: AiSAQ layout/cache policy, page no-cache/node-cache/whole-page navigator allocations, and PipeANN codec/beam-or-pipe branches. Only within-branch nearby parameters use earlier tuning QPS to propose a representative. Final top2 selection follows the contemporaneous repeats; old QPS is neither normalized nor included in final ranking. This addresses the candidate-pruning concern once the branch pool and common-epoch selection evidence are frozen. No additional baseline mechanisms are requested. The final paired10%/contamination rule still needs to be explicit in the frozen analysis record.
