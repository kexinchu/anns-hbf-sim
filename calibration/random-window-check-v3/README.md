Full frozen 24704-request CHECK replay after allocation-free scan change. CPU-only execution budget 7200 seconds per case, separate from unchanged simulation protocol and 5% criterion. Existing completed 256B cases reused from check-scan-v1 with matching binary hash; both 4KiB cases run in full. Old failures remain immutable. Calibration and ANNS performance gates remain closed.


## Complete result

All four frozen 24,704-parent runs now exit zero (98,816 parents total). Complete stdout and stderr/device event digests match the separately compiled indexed baseline in random-window-v2 exactly. Both 4KiB CHECK cases finished; payload-v3/4096 took 4274.03 host seconds. The completed 256B outputs were reused only with the same executable hash. The full manifest and independent audit are included. partial-build-diff.json is retained as a historical three-case snapshot, not the final verdict.

All 32 completion windows retain QD128 average occupancy; all twenty prescribed consecutive triples among windows 2..8 satisfy max/min <= 1.05. The largest ratio is 1.0034826631. Integer/rational window-duration and occupancy/sense accounting checks pass. Original four-round failures and earlier 600/1800-second execution failures remain unchanged. Additional negative validation modifies the final 4KiB completion by 1 ps while preserving every preceding byte and confirms rejection.

Scope: frozen pre-memo CHECK executable SHA 07cb81e03325f590bf5b67905e17880ee62e0be14fb9236e58dda1b0ba1ddb0a, not a new all-current-HEAD run. This closes the previously missing full-long-build comparison; the two builds share the device core and are not independent physical models. Python interval/FIFO checks have their own stated limits. No blanket steady-state claim for other seeds/QDs/workloads; no paper curve reproduction, hardware calibration, fit, or performance gate change.
