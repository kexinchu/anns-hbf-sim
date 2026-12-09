# Dense-union BIGANN GEMM control: prepared, not executed

`bigann_union.py` is an independent control for B=8/32/128. It imports no CUDA during source parsing; only a Python AST check has run. GPU compilation, cuBLAS execution, capture and numerical correctness remain for the coordinator's exclusive GPU1 slot after the other workload finishes. Estimated total runtime is roughly 1–5 minutes including first compilation, not a measured promise.

For each batch, GPU `cp.unique` produces original-ID union, first occurrence and inverse membership. A fused GPU kernel gathers each union vector from its first real input occurrence, converts uint8 to exactly representable FP16 and computes uint32 norms; queries are converted/normed similarly. cuBLAS sees column-major M=union size, N=batch size, K=128, using transpose on the stored [U,128] array. FP16 inputs, FP32 output/compute32F, math mode16, and TF32 override0 match the strict FP16 comparison. The full [B,U] dense matrix is written. Tensor-core use itself is not inferred from this API and would require profiler confirmation.

Only dots addressed by each query's original inverse membership are converted into (distance<<32)|ID keys. No union-only candidate enters that query's top10. Existing `select256` and `merge1024` are reused unchanged. For uint8 D128, each norm is at most8,323,200 and the sum of two norms at most16,646,400, below2^24; strict FP32 integer-distance reconstruction is therefore testable without an inherent FP16 input approximation. The run must still verify every final key against original reference_keys.npy, plus all eligible integer keys in initial calibration/diagnostic batches.

The first128 rows are used for compilation/warmup/correctness only. Confirmation uses rows128:1024, all896 queries for each B and each of three repetitions. All individual batch wall times and returned-key hashes are retained; each repetition also saves its complete answer array. CPU np.unique audits the GPU first/inverse/union maps only outside measured intervals.

Two timing scopes are separate:

- Main host-payload→returned-keys wall time includes CPU copy to pinned buffers, H2D, GPU unique including its dynamic-output host synchronization, dynamic allocation, gather/layout/norms, dense GEMM, eligible-only key reconstruction/selection, and D2H. Event envelopes and actual host issue/blocked spans are saved, but asynchronous host phase ends are not mislabeled as GPU completion.
- One separate synchronized diagnostic per B measures each stage through actual completion. Its extra synchronization is not included in the main performance rows. A fixed-input, preconstructed-metadata CUDA graph includes gather/layout/norms, GEMM and selection, while explicitly excluding unique, H2D/D2H and allocations. Graph timings are graph spans, not sums of profiler kernel activities.

At B128 and a maximal2,560,000-row union, the score buffer is1,310,720,000 bytes. Input, FP16 union, maps/norms and selection scratch keep the planned working set well below32 GiB; runtime pool and allocated-device deltas are checked. GPU1 scheduling remains the coordinator's responsibility. The script asserts physical CUDA_VISIBLE_DEVICES=1 and cloudsys02, uses the existing grouped_blas helper's /dev/shm cache requirements, and never opens an NVMe dataset producer.

Example coordinator command after copying this script alongside `grouped_blas.py` and `bigann_kernels.cu`, using the existing environment variables and Python environment:

```sh
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 python bigann_union.py \
  --data /dev/shm/kec23008-anns-distance-shapes-20261119/bigann-data \
  --out /dev/shm/kec23008-anns-distance-shapes-20261119/bigann-union-v1 \
  --batches 8,32,128 --repeats 3 --graph-repeats 5
```

The purpose is to measure whether a dense union's much larger arithmetic workload is compensated by its GPU execution efficiency. The prior shape count is not used as a timing substitute or to select the winner.

## Stream and timing correction before execution

All Batch GPU methods and graph capture now enter the dedicated stream explicitly through an `on_stream` wrapper; nested calls avoid reentering the same context. RawKernel launches additionally pass `stream=stream`, and array transfers/audit retrievals name the same stream. This does not depend on the initial `stream.use()` surviving a library context change.

Ordinary `run(sync_stages=False)` creates/records **no CUDA events**. Its wall endpoint is the return from `cp.asnumpy`; memory accounting, hashes and validation follow outside that interval. Per-stage host clocks remain actual issue/blocked spans, not implied GPU completion times. CUDA events and per-stage synchronization are confined to the separately labeled diagnostic; graph timing retains its explicit captured event nodes. Python AST validation passed after this change; GPU execution remains pending coordinator scheduling.
