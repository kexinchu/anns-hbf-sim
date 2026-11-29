# Independent online payload acceptance, v1

Baseline: `5c319e1dbda8f69ba53abbcb199f15983f405b6e`.

The previous payload verifier accepted a trace with the final summary removed and a trace whose first reserve was replaced by an unknown event. `before-after.json` records those exact old/new comparisons. This was an acceptance gap, not evidence that the simulator emitted such traces.

The extracted oracle now requires one final successful summary, monotonic integer event times, unique admission and stages, exact reservation duration and predecessor, bounded slots/page QD, no request ID reuse, unique requested pages, complete byte-derived page coverage before compute admission, exact stage completion times, disjoint shared link/MAC/sort reservations, scalar original-vector distances/full-sort top-k, and release only after result egress. It rejects unknown events. The oracle does not import simulator code.

Three archived positive layouts pass. 84 corrupted/fault traces are rejected, covering removed/duplicated stages, absent/duplicated/invalid summary, unknown events, reversed time, bad reservation duration, unrequested pages, wrong distance, overlapping shared ingress link with otherwise valid duration, and successful process exits with wrong-page data. A subprocess failure after planting an old successful verdict leaves `valid:false`, never the old success. A run killed before normal completion may retain `state:running`, but cannot retain a valid verdict. Old raw traces may remain in a reused output directory; they are not a valid new run without the final valid verdict.

The actual EventLab executable is also rerun with the stronger oracle; final artifacts are stored separately from all previous evidence. No simulator timing, scheduling, window, fitting or acceptance threshold is changed. This strengthens functional evidence; it does not resolve hardware calibration, general steady state, cross-stage reset/cancellation or HAVEN paper-curve reproduction. Performance remains disabled.

Final real online rerun passed all three layouts (two queries each) and 8 negative checks. The stronger oracle also accepted all three archived full-library sanitizer normal traces; that replay is explicitly not a fresh sanitizer execution.
