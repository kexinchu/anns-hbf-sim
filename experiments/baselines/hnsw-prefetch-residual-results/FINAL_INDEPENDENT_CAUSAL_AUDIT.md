# Final independent causal audit

Audit date: 2026-11-16. Host: cloudsys01.engr.uconn.edu. Reviewer: cheap_predictor agent. Read-only review of frozen primary policy and simulator; no model, selection, or fresh-result modifications. All test execution and artifact generation occurred remotely.

## Findings

1. Ready-frontier gate is causal. It inspects current frontier IDs and UPPER/pinned/current host residency only, before any exact frontier or PQ score access. If every raw vector is resident, it emits known queue neighbor groups, charges no predictor or early-exact work, leaves exact_scored_this_wave zero, and pays mandatory distance work at the normal barrier. It never treats merely outstanding or bank-buffer-resident pages as host-ready raw vectors. Poison-score regression passes.
2. Outside this gate, exact frontier values are read only after current upper/pin/host residency is established. Calibrated c/t scores compare against exact-known queue scores; raw PQ/PCA gates use a surrogate reference. Standalone forbids resident-exact priority mixing. No future parent is consulted by these branches.
3. prepare() materializes candidates before the simulator advances preparation/scoring time. A raw vector completing transfer during that interval does not change the earlier decision; the dedicated poisoned-score regression passes. Current demands can progress during this interval, but candidate prefetches are not issued until it ends.
4. Mandatory exact work uses remaining-vector count after early exact credit, evaluated through the measured count curve. Zero remaining work costs zero. Partial early and barrier kernels retain their respective costs. Query lookup/projection preparation is charged once on the first actual approximate scoring wave; resident-only queries skip it.
5. Driver saves remote_frozen_selection.json before loading fresh traces. Current remote_experiment.py and scenario_simulator.py SHA256 values match remote_run_manifest.json. This audit did not read fresh latency results. Static source ordering and matching hashes are evidence of the declared workflow, not a general proof about all prior human access.

## Scheduling limitation

Hybrid collects predicted frontier-neighbor groups followed by known queue groups into one candidate list, then issues that entire list only AFTER query-preparation, approximate scoring, and any early cached-exact cost. Therefore already-known ordinary queue prefetch is also delayed by PQ work. Ordinary queue-only prefetch has no such score-only delay. This is a real implementation restriction, not information leakage. A negative hybrid result cannot rule out an asynchronous compatible design that issues ordinary queue prefetch first, scores PQ concurrently, then appends predicted groups under the same outstanding window and nonpreemptive bank/channel costs. Such a design could also hurt through occupied speculative slots; improvement is not guaranteed. No claim of optimality is warranted, and no post-freeze redesign was made.

All 12 frozen PQ/PCA selections are labeled standalone with skip_ready_frontier=True. Their precise behavior is standalone top-k prediction on non-ready waves, switching to known queue8 on fully ready waves. Report this switch explicitly rather than describing them as pure standalone predictors.

The ready branch returns before optional idle filtering and graph-cost accounting. Frozen configurations use score_only and idle=False, so this does not affect the audited primary run; other timing modes or idle=True need a separate correction/review before use. Metadata and graph/controller processing remain omitted in score_only. Results remain measured-cost-driven event replay, not measured hardware end-to-end search.

## Verification

- remote_final_policy_audit_tests.log: 12/12 current policy and independent causal tests pass.
- remote_final_distance_audit_tests.log: 2/2 measured-distance-curve tests pass.
- Earlier remote_scenario_event_tests.log: 14 analytic event assertions rebound to the actual scenario_simulator passed before the final count-curve extension.
- Frozen source hashes checked against run manifest: both match.

No primary policy or fresh selection was changed during this audit.
