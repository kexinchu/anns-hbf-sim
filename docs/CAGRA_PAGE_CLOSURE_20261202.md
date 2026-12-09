# CAGRA graph / CUDA / modeled HBM-HBF functional closure

## Result and scope

2026-12-02: functional closure passed on cloudsys02, RTX A6000 GPU 1,
UUID `GPU-474505f8-4b3d-0ba7-65de-8014425baee0`, cuVS 26.02.00.
GPU 0 became occupied before launch; the availability guard refused that launch.
No other GPU task was stopped. A6000 uses GDDR6; HBM and HBF below are models.
Performance experiments remain disabled (`performance_ready=false`).

Official cuVS CAGRA builds a degree-32 graph (intermediate degree 64,
NN-descent). Native CAGRA search is recorded separately. A custom deterministic
beam-64 traversal, expanding four nodes per round for at most 64 rounds, reads
both graph adjacency and vectors through a bounded page service. It is not the
native CAGRA search kernel. Inputs are seeded synthetic integer-valued FP32,
32 dimensions; these are functional stress cases, not BIGANN qualification.

| Points | Queries | Backing bytes (vectors + graph) | GPU page frames tested | Page completions per frame setting | Paged Recall@10 | Native CAGRA Recall@10 |
|---|---:|---:|---|---:|---:|---:|
| 4,096 | 4 | 1 MiB | 1 / 2 / 8 | 4,342 | 1.00 | 1.00 |
| 16,384 | 2 | 4 MiB | 1 / 2 / 8 | 3,409 | 1.00 | 0.95 |

Each frame is 4 KiB. All 18 paged query executions matched the CPU reference
at every recorded expansion step (frontier, new IDs, beam IDs and distances),
across 23,253 page completions. Both positive runs exited 0. Native and paged
search have different algorithms/work budgets; their recall is not a speed or
quality comparison. Few synthetic queries cannot establish general recall.

## What the closed loop checks

`graph_page_server` receives page requests and runs EventLab HostDriver,
DeviceDriver, links, queues and request assembly. Successful HBF completion
permits an OnlineHbm frame write followed by a frame read. Only after completion
and resource drain does the server release the batch to Python. Python copies
actual backing bytes into finite CUDA frames, synchronizes a CUDA event, reads
adjacency or computes squared distances using CUDA, then synchronizes consumption
before frame reuse. Every batch must complete with no pending host/device work
or resident HBM bursts.

The CPU reference uses direct graph access and integer distance arithmetic.
The traversal policy function is shared with the paged implementation: this is
an independent data/arithmetic check, not an independently implemented traversal
state-machine oracle. Exact exhaustive CPU top-10 supplies recall ground truth.

The negative run changes actual vector backing bytes by +32 after creating the
reference. It exits 1 with `CPU/GPU graph divergence query 0`. Thus validation
does not merely trust a successful memory completion flag. An earlier CuPy
`Event.query` API failure is preserved; the corrected implementation uses actual
event synchronization. A failed launch/API run is not counted as a pass.

## Model and evidence limits

- EventLab checks symbolic content; actual vector/graph bytes are a Python
  sidecar, not serialized through its wire packets. End-to-end wire payload
  corruption coverage is therefore not established.
- HBF configuration: two channels, 4 KiB striping, AllRegular reads, payload-v3
  link accounting, finite Core bandwidth 16 B/ns; 2.72 us sense is an assumption.
  This test does not settle OCP bandwidth accounting or certify OCP conformance.
- OnlineHbm uses default modeled timings, bounded bursts and FCFS per pseudo
  channel, with refresh disabled. No physical HBM calibration is established.
- Search control, visited state and beam are CPU-side. The frame budget bounds
  page storage only, not total GPU allocation or all retrieval state.
- Copies/consumption are synchronous. This does not validate asynchronous CUDA
  races, native GPU graph traversal, throughput saturation or billion-scale use.
- GPU compute wall time does not enter modeled time. `model_end_ps` is a memory
  gate timeline, not end-to-end latency; it must not be converted into ANNS QPS.
- The tested resource extreme is one page frame with a 1,024-page backing set,
  not the maximum scale or performance of a GPU-HBM-HBF system.

## Reproduce and inspect

Build `graph_page_server` in Release using the repository's pinned dependencies.
Use a free GPU and an environment containing NumPy, CuPy and cuVS 26.02.00:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target graph_page_server -j4
CUDA_VISIBLE_DEVICES=<free-device-uuid> python gpu/cagra_page_closure.py --server build/graph_page_server --out results/n4096 --n 4096 --queries 4
CUDA_VISIBLE_DEVICES=<free-device-uuid> python gpu/cagra_page_closure.py --server build/graph_page_server --out results/n16384 --n 16384 --queries 2
# Expected failure, specifically CPU/GPU graph divergence:
CUDA_VISIBLE_DEVICES=<free-device-uuid> python gpu/cagra_page_closure.py --server build/graph_page_server --out results/corrupt --n 4096 --queries 1 --corrupt
```

Evidence archive: `gpu/evidence/cagra-page-20261202/evidence.tgz`. It contains
inputs including actual built graphs, graph hashes, step traces, per-batch logs,
reports, exit codes, GPU snapshots, failed attempts, source/binary hashes and
build logs. Graph build can vary across executions; replay comparisons must use
the saved graph rather than assume another build has identical edges.
