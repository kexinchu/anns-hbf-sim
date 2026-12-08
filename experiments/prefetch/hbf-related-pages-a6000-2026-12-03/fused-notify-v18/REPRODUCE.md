# Reproduction

Original host: cloudsys02.engr.uconn.edu. Isolated directory: /dev/shm/hbf-fused-notify-v18-20261206. Build with `bash build_final.sh`, using the unchanged simulator libraries and graph/data paths recorded in provenance.json. GPU1 A6000 is guarded; do not run on an occupied device.

The existing smoke input is created by `python3 guard.py ./cosim_hbxim 1 80 81 0 10 smoke`. Then run `python3 run_v18.py >run.log 2>&1`. The runner audits smoke, runs and audits B8 smoke and four correctness stresses, then executes two repeats each of B8 and B1 on q144..175 with FULL_WARM and rotated/reversed mode order. It audits all formal search paths and first-burst physical ledgers and writes CHECKED. After CHECKED, run `bash postcheck.sh >postcheck.log 2>&1` to derive tables, queue evidence, provenance and final acceptance.

Modes:0 no prefetch;6 original immediate prefetch;8 fused sparse notification;9 query-local admission;10 both. All use the same full-search semantics, beam128/width64,64 active predictions/query,8192 staging frames,1024-page score batches and physical HBF/HBM parameters. Stress runs are excluded from averages.

Read REPORT.md and CONCLUSIONS.md with FINAL_ACCEPTANCE.json. Raw full-*.jsonl are per-query end-to-end responses; burst summaries and event/search logs retain service/overlap and correctness evidence. B8 response means finish-minus-arrival for each of eight simultaneous queries, not burst latency divided by eight. Four arrival groups are the B8 resampling unit; this is a small historical workload and no claim of universal optimality.
