# Reproduce primary full-search measurements

Remote directory: `/dev/shm/hbf-graphnext-v6-20261203` on
`kec23008@cloudsys02.engr.uconn.edu`. guard.py binds only A6000 GPU1 UUID
`GPU-474505f8-4b3d-0ba7-65de-8014425baee0`; refuses foreign GPU1 processes.
GPU0 workloads were left intact. Root disk was not used for large artifacts.

External data: graph/order/inverse files under
`/home/kec23008/hbf-blockgraph-2026-11-24/`; first 10M rows of the 25M x 200
FP32 `/dev/shm/hbf_gemm25m_base.f32`. queries.f32 and gt.u32 are bundled.
Source full vectors and graph are not bundled; check_gt.py checks 48 exhaustive
query ground truths, including all 40 primary queries, with TF32 disabled.

Build (CUDA flags preserved):

```sh
TMPDIR=$PWD/compiler-tmp /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false -I/home/kec23008/hbf-official-topk-2026-11-20/faiss-src search.cu -o search
```

Each primary subdirectory contains queries.f32, gt.u32, guard.py, selected.cfg.
selected.cfg contains `128 k 0` for k=0..4, and `128 4 1`. Width64 is fixed in
search.cu. From each corresponding directory:

```sh
python3 guard.py ../search 80 88 2 0     # primary0-hard
python3 guard.py ../search 80 88 2 20    # primary20-hard
python3 guard.py ../search 112 144 2 0   # primary0
python3 guard.py ../search 112 144 2 20  # primary20
```

CLI: q0 q1 mode latency_us. mode2 reads selected.cfg. latency_us=0 performs
native resident execution; 20 inserts real GPU waits before copy in the
complete execution. End-to-end wall is measured directly, including control
and final result transfer. Profile rep=3 is separate from timed reps=0,1,2.
rep=-1 is a 16-group warmup and is not a complete measured query.

From the parent:
- `python3 summarize.py SUBDIRECTORY` for the four primary directories.
- `python3 audit_primary.py`: native0/native20 results, original v4 baseline
  equivalence, means and paired query bootstrap.
- `python3 audit_trace_paths.py`: exact ordered trace hashes and valid addresses.
- `/home/kec23008/miniconda3/bin/python audit_navigation.py primary20`:
  independent CPU reconstruction of complete search, all five whole-group k
  values for the first query, plus an illegal-address negative test.
- `python3 guard.py /home/kec23008/miniconda3/bin/python check_gt.py`:
  exhaustive GPU GEMM + FP64 rerank ground-truth check (correctness only).
- `python3 make_report.py`: report and CSV.

native_v4_reference.jsonl is extracted from archived retry-v4 traces for the
same 40 queries. It is used for k=0 functional comparison, not substituted for
new search timing. Full raw new traces/timings and the reference are bundled in
raw_evidence.tgz; compact audit/report JSON files are also extracted locally.

The width1 pilots were rejected as the primary comparison because they changed
v4 navigation and failed the preliminary quality gate. Their raw evidence is
retained; tunelarge was stopped intentionally and is incomplete. Final code
restores width64. select_pilot_config.py is unused by the primary run; it was
renamed from select.py because the old filename shadowed Python's stdlib select
module during the first attempted ground-truth check. That failed import was
outside measurement; the log is preserved and the ground-truth check rerun.
