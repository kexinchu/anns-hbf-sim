# Reproduce

Remote root: `/dev/shm/hbf-concurrent-v7-20261204` (tmpfs; local archive is durable evidence).

Inputs: `/home/kec23008/hbf-blockgraph-2026-11-24/{graph.u32,order.u32,inverse.u32}` and first 10M vectors of `/dev/shm/hbf_gemm25m_base.f32`. Query and GT files are archived. Large base/graph inputs are referenced, not bundled.

```sh
mkdir -p compiler-tmp
TMPDIR="$PWD/compiler-tmp" /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false -I/home/kec23008/hbf-official-topk-2026-11-20/faiss-src run.cu -o run
```

Create baseline/native/ideal20/banks20 directories, copy queries.f32, gt.u32 and guard.py into each. Run from each directory via guard (binds the documented GPU UUID and rejects competing processes):

```sh
python3 guard.py ../run 0 base
python3 guard.py ../run 0 full
python3 guard.py ../run 1 full
python3 guard.py ../run 2 full
```

Run baseline first, `analyze.py baseline`, then `gate.py`; gate also requires historical `/dev/shm/hbf-graphnext-v6-20261203/native_v4_reference.jsonl`. Only after gate passes run the full modes. From root run `python3 analyze.py native`, likewise ideal20 and banks20. Then miniconda Python `audit_navigation.py`; via guard execute miniconda Python `check_gt.py` (requires torch). All original execution outputs are in archive.

The code only calls v7 main, includes helper setup from base_main.cu and existing score/top-k kernels. Unused legacy functions in included files are not executed. Runtime capacity failure aborts instead of silently truncating search.
