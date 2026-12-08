# Reproduce v20

Use a fresh output directory on cloudsys02.engr.uconn.edu; do not overwrite the archived run. Copy the source/scripts/configs from this directory and copy libbackend.so, queries.f32 and gt.u32 from /dev/shm/hbf-fused-notify-v18-20261206. The original dataset/model dependencies remain at the paths recorded by provenance.json. The GPU binary must remain byte-identical to v18.

Run `bash build.sh`, then `python3 -u run_v20.py >run.log 2>&1`. The runner performs both-rule smoke tests, five new-rule stress tests, verifies both pressure branches and then runs the fixed768-search protocol. It guards GPU1 UUID GPU-474505f8-4b3d-0ba7-65de-8014425baee0 and refuses a busy device. Do not run overlapping measurement jobs.

The runner audits exact CPU search paths and all physical ledgers after the GPU searches. CHECKED means those audits passed. Then run `python3 postcheck.py >postcheck.log 2>&1`: it reconstructs all resource timelines, compares all six conditions, generates tables, hashes dependencies and writes FINAL_ACCEPTANCE.json. Resource reconstruction uses only captured events, not new search runs or invented timing costs.

Modes0/8/10 mean no prefetch, fused global-demand-priority prefetch, and fused query-local arbitration prefetch. PRESSURE_NORMAL_FIRST=0/1 is the only experimental rule switch. Formal results are full-b*-r*-p*.jsonl, excluding warm/stress/smoke. Each per-query response is finish minus arrival; B8 arrival is simultaneous and response is not makespan divided by8.

If an audit fails, retain the original results and failure logs and fix/inspect the verifier or implementation as warranted. Do not silently overwrite a completed performance condition or infer a missing result by subtraction. See IMPLEMENTATION_REVIEW.md for the inherited late-prefetch checker issue already corrected in this run.
