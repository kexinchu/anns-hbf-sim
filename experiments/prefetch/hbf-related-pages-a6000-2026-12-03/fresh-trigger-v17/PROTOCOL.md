# Fresh exact-score successor prefetch (v17)

Frozen before smoke results. Inherits v16 source/model/data; not a new index or PQ method.

- Modes 0: no prefetch; 3: original graph-related top-parent ready-only piggyback; 6: fresh-score immediate transport; 7: same signal, hold transport until wave merge starts.
- Each mandatory scoring batch returns its maximum exact sortable score key. Trigger iff it improves this wave's previous maximum and beats the old committed top10 threshold. Seed wave allowed (empty frontier). Traverse only this cached source node's 64 neighbors. Exclude all seen/current-demand and previously proposed pages. No future scores, future demand trace or GT enter decisions.
- At most64 active speculative pages/query, same global8192 staging frames and mandatory1024-page batches. No parameter sweep. The signal GPU reduction, cached adjacency extraction and pinned host notification are included in measured service; functional gather/setup excluded exactly as v16. signal_cost includes advance plus selector plus notification, not selector alone.
- Modes6/7 only move pages. Do not score/merge speculative pages until normal traversal demands them. Thus logical demand waves, scores, results and stopping must match baseline. This experiment tests latency hiding, not reduction of logical rounds.
- After the next navigation, promote its demanded predictions first, then retire unused predictions. Queued requests cancel; ready frames release; in-flight expired predictions keep their resources until completion (or promotion). Subsequent normal demand can reread discarded pages. Never predict a page twice/query.
- Mode7 holds pending predictions until merge start. Same online rule and costs; actual proposal sets can differ if physical timing changes score-batch composition.
- Each burst uses the existing physical HBF/HBM model and measured A6000 GPU jobs, drains before next burst. B8 means simultaneous eight requests, mean individual completion-arrival, not batch makespan/8. This is simulated HBF, not HBF hardware wall-clock.
- Audits: independent CPU replay of every frontier/demand set and every fresh signal; matched baseline IDs/wave hashes/rounds; ledger visibility, resource conservation, in-flight drain; late and constrained-frame stress checks.
- Smoke q80 B1 and q80..87 B8. Formal q144..175, two repetitions, B1/B8, rotated/reversed mode order, fresh baselines. Existing GT audit reused. These are historical evaluation queries, not a pristine external test set.
- Report read traffic, true ready/in-flight demand reuse separately from admissions, source and notification cost, distance scoring, control/merge, response latency, recall and rounds. A policy is not declared helpful on hit-rate alone.

## Notification implementation correction before formal runs
Initial smoke used one D2H graph copy per scoring child. Preserve it under dma-notification-diagnostic. Final implementation writes the small signal into mapped pinned host memory, with system fence and CUDA completion-event synchronization before CPU consumption. Kernel and notification remain timed; simulated visibility remains the measured child completion. See NVIDIA CUDA Programming Guide mapped memory synchronization requirements. This changes transport implementation only, not signal rule.

## Additional correctness-only stress
After formal timing, TEST_BATCH=4 on q80 modes6/7 deliberately exposes earlier, noisier batch maxima to exercise unused prediction retirement. This is not a performance parameter sweep and is excluded from all formal means. Re-run smoke negative tests for fabricated source IDs and illegal successors.

The stress-late log adds an intentional100ms to speculative read completion via TEST_PREF_DELAY_PS=100000000000. Its hundreds-of-ms outcomes are correctness stress results, not ANNS performance. Formal runs have no TEST_* overrides and use20μs HBF media latency. stress-frames uses128 staging frames rather than8192; stress-expiry uses4-page scoring batches rather than1024.
