# Independent agent review of final evidence and claims

2026-11-23. All three existing branch agents read `RESULTS.md` after the actual
measurements and offline audits. These are independent internal agent checks,
not external human peer review. No new searches were run during review.

- **Page reviewer: PASS.** Checked main table, all four cache ablations, read/miss
  counts, profile host waits, source-defined wave meanings, matched outputs, and
  the independent5^5 bootstrap. Confirmed the Starling/Octopus lower endpoint1.089
  does not pass the predeclared1.10 requirement. Checked that stopping the old
  witness/controller argument is not a global B/C or paper-direction rejection.
- **Pipe/statistics reviewer: PASS.** Checked actual QPS/recall/RSS/read bytes,
  the Pipe/Starling intervals, all four cache intervals, profile discovery depth,
  observed inflight and unexpanded/repeated requests. Confirmed that counter or
  profile data never replace timing-run bytes. Suggested clarifying that reads
  repeat within each cache setting while switching the cache changes physical
  misses; this wording was adopted. No numerical or inference correction needed.
- **AiSAQ/correctness reviewer: PASS.** Checked218 selected/aux cases and1,895,040
  exact FP64 distances, plus10 independent anchors; all42 byte certificates and
  six stage reconciliations; zero external PQ I/O for selected full layouts;
  cache reconstruction and peak-RSS accounting; host-call versus NAND-time limits.
  Confirmed that all stated numbers match the actual JSON and that the conclusion
  does not claim universal absence of GPU/HBF optimization space.

The final artifact manifest binds the reviewed report, analysis files, sources,
frozen configuration and the raw archive. Original invalid tuning runs and old
preparation checkpoints remain preserved separately.
