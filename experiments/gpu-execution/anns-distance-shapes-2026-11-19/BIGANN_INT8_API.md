# Exact INT8 baseline: implementation and execution record

Execution update: smoke, all 896 held-out queries × three repeats for every B1/8/32/128 × N1/N4 configuration, matched 32 MiB-touch resident graph replay, and separate CUPTI diagnostics are complete. See `INT8_RESULTS.md` and `INT8_FINAL_AUDIT.json`. The preparation description below preserves the interface rationale; GPU support and correctness are now verified, while Tensor Core instruction use remains unproven.

## Verified API contract

The [cuBLAS 12.9.2 StridedBatchedEx reference](https://docs.nvidia.com/cuda/archive/12.9.2/cublas/index.html#cublasgemmstridedbatchedex), section 2.8.14, lists signed INT8 A/B, signed INT32 C and scale values, and COMPUTE_32I. Its alignment note requires each A/B pointer to be aligned to four bytes and lda/ldb divisible by four. The linked regular-layout IMMA requirements additionally list TN operation, aligned pointers, leading dimensions divisible by four, and M/K divisible by four. These listed conditions do not impose N=4. N=1 and N=4 are separate arms and both have now passed actual dispatch and correctness checks. API success alone cannot identify the dispatched instruction path; Tensor Core instruction use remains unproven.

`INT8_HEADER_PROOF.json` records installed library 12.9.2, exported symbol, header hashes and values CUDA_R_8I=3, CUDA_R_32I=10, COMPUTE_32I=72. This check creates no CUDA handle. Math mode is DEFAULT=0; alpha/beta are signed int32 1/0, algorithm DEFAULT=-1.

## Exact semantics

For every coordinate, x'=x−128 and q'=q−128 are exactly representable signed int8. Their differences equal original u8 differences, so L2 = norm(x') + norm(q') − 2 dot(x',q'). For D128, each norm and absolute-dot bound is 2,097,152, and a conservative intermediate absolute bound is 8,388,608, far below signed int32 limits. L2 is at most 8,323,200. Packed keys retain `(distance << 32) | original_id`, including exact ID tie-breaking.

`cpu_proof.json` is the executed remote-only proof: all 65,536 one-coordinate u8 pairs satisfy the identity; real queries 0/127/128/129/1023 match all 20,000 candidate distances and the existing old top10 reference. This is not GPU correctness evidence.

A is signed candidate rows laid out as column-major [128,20000], transposed for GEMM. B is column-major [128,N] per query, with original shifted query in column 0 and signed zeros in every dummy column. C is column-major [20000,N]. Strides are 20000×128, N×128, and N×20000 elements. Only C column 0 feeds eligible keys and existing select256/merge1024. All instance bases meet sixteen-byte alignment; all leading dimensions are divisible by four.

## Independent implementation and timing

`bigann_int8.py` and appended-source `bigann_int8_kernels.cu` do not modify existing main/kernel/wrapper files. Default shapes are B=1/8/32/128 × N=1/4. Both arms upload the same u8 payload and retain a signed candidate copy of exactly 1× raw candidate bytes. N4 has 4× API dot pairs and score output; these are explicitly counted, not credited as four useful queries.

Each arm warms on queries 0..127, then checks all 896 held-out queries against old REF for three repetitions. Every ordinary host-wall sample includes copying into pinned host buffers, H2D, signed conversion+norms, GEMM, keys+top10, and D2H, with no timing events inserted. Allocation and fixed scalar metadata are outside this wall and separately recorded. The fixed graph includes conversion+norms, GEMM, keys+top10. A separate GEMM-only graph excludes conversion and selection. Both use external timed event nodes inside the graph; reported spans include device scheduling, and are not profiler kernel-active sums. A separate 32 MiB touch experiment is a cache perturbation, not certified eviction. Explicit stream preservation and kernel stream arguments avoid the earlier prepare context bug.

GPU smoke checks every candidate key at query offsets 0/128/129 for B1/B8, and verifies all dummy C columns are exactly zero. Unsupported API status is recorded without changing type or falling back silently. All failures retain `results.json`; an all-unsupported run has no performance claim. Dataset/source hashes and answers are retained where available. Main freezes source hashes at start and checks them at completion.

Commands below describe the executed basic paths. The final matched resident replay used the separate `bigann_int8_tracegraph_v2.py` driver, and CUPTI used `bigann_int8_activity.py`. GPU execution always used the main agent's exclusive GPU1 window.

```sh
cd /dev/shm/kec23008-anns-distance-shapes-20261119
export CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$PWD/tmp CUPY_CACHE_DIR=$PWD/cupy-cache CUDA_CACHE_PATH=$PWD/cuda-cache XDG_CACHE_HOME=$PWD/xdg-cache
/home/kec23008/miniconda3/envs/gpu-anns/bin/python bigann_int8.py --smoke --data bigann-data --out /dev/shm/kec23008-anns-distance-shapes-20261119/int8-smoke-v1
/home/kec23008/miniconda3/envs/gpu-anns/bin/python bigann_int8.py --run --data bigann-data --out /dev/shm/kec23008-anns-distance-shapes-20261119/int8-main-v1
# Separate profiler invocation, narrow B128/N4; --profile has no benchmark samples.
/home/kec23008/miniconda3/envs/gpu-anns/bin/python bigann_int8.py --profile --batches 128 --columns 4 --data bigann-data --out /dev/shm/kec23008-anns-distance-shapes-20261119/int8-profile-v1
```

This is an additional compatible cuBLAS baseline, not proof of global optimality: cuBLASLt algorithm searches, specialized packed IMMA layouts, alternative GEMM orientations and persistent fusion remain outside this implementation. Successful FP16 or INT8 dispatch is not itself Tensor Core evidence; inspect actual kernels/instructions/counters separately.
