# Reproduction

Remote work directory: `/dev/shm/hbf-pagecap-v5-20261203` on
`kec23008@cloudsys02.engr.uconn.edu`. All GPU runs were guarded and bound to GPU1
UUID `GPU-474505f8-4b3d-0ba7-65de-8014425baee0`. GPU0 jobs were not changed.

External inputs: `/home/kec23008/hbf-blockgraph-2026-11-24/{order.u32,inverse.u32,graph.u32}`;
`/dev/shm/hbf_gemm25m_base.f32` (first 10M of 25M vectors); archived queries.f32
and gt.u32 copied into the working directory. These original datasets are not
bundled. `check_gt.py` independently checks the 48 query ground truth sets.

Build each CUDA entry using:

```sh
TMPDIR=$PWD/compiler-tmp /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false -I/home/kec23008/hbf-official-topk-2026-11-20/faiss-src pagecap.cu -o pagecap
```

Same flags for pagecap-validation.cu and small_micro.cu. Model:
`g++ -O3 -shared -fPIC hbf_model.cpp -o libhbf_model.so`.

Initial scan: `python3 guard.py ./pagecap 80 96 8192`. Save outputs in tune/.
Extended scan, in extended-tune/ with its frozen validation.cfg:
`python3 guard.py ../pagecap-validation 80 96 32768 --selected`.
Run summarize.py in each output directory, retaining analyze.py and model library.
`select_validation.py` writes root validation.cfg and frozen_selection.json.
Diagnostic validation in test/:
`python3 guard.py ../pagecap-validation 112 144 8192 --selected`.
It did not pass tuning recall; this is explicitly not a qualified configuration.

`python3 guard.py ./small_micro` measures 1..17-page scoring and scoring+top128
with 256 operations per CUDA graph, 3 warmup graph launches and 7 event repetitions.
Synthetic warm payload and repeated frontiers are stage-cost proxies, not search
outputs or a matched performance validation. Ground truth and correctness checks
use real vectors separately.

`fixed_replay.py` reuses the extracted, bundled fixed_native_traces.jsonl and
fixed_trace_costs.json from retry-v4. It preserves visited sets and assumes
associative exact top128 merges, all current-wave addresses known, and captured
payload dispatch. Changing chunk size does not remove graph search dependencies.
The replay includes two-buffer occupancy and finite active IO, with independent
Python/C++ event-engine checks.

`check_payload.py`, `check_gt.py`, `final_audit.py`, `fixed_replay.py` and
`collect_report.py` produce audit/report artifacts. final_audit.py expects root
per_query.json to concatenate tune/per_query.json and test/per_query.json.

The serial-centroid-diagnostic folder preserves the intentionally stopped earlier
implementation. Its repeated centroid evaluations were replaced by parallel
once-per-candidate computation; 264 q80 result/checkpoint combinations agree.
No results from that serial implementation enter the reported new measurements.
