# Source audit checkpoint

No new kernel correctness blocker identified; mapping requires actual correctness gates. Two diagnostic scope improvements reported to root.

No GPU or numeric benchmark was started. Exact reviewed source hashes are in SOURCE_AUDIT_CHECKPOINT.json.

- **T2I BM8 stripe — closed**: Fragment scatter bounds r<BM, fused selection stripe+r<BM and materialized store r<BM all present; prior16-row boundary defect fixed.
- **BIGANN accumulator mapping — reviewed_requires_smoke**: Uses actual Mma::Operator::IteratorC TensorRef row-major BN, warp offset row=w%(BM/WM),col=w/(BM/WM), then store fragment and barrier. Uses only query row0 for keys; Mpad rows cannot enter result. Expected mapping, but static review cannot replace score/key checks for every compiled template and tail.
- **Strong cuBLAS selector — closed**: New bench.py builds four-query-warp selectors512/1024 from legacy kernel, dispatches ceil(M/4),128threads; previous concern based on baseline.py alone resolved.
- **Activity interval sweep — pass_with_scope_notes**: Clipped interval union/intersection, same-timestamp endpoint handling and kernel-multistream counts are sound for one device. Name sums currently untrimmed vs clipped interval denominator; use common clipping or reject out-of-window records. Assert device homogeneity and raw count vs summary to strengthen acceptance.
- **Profile marker extent — scope_correction_requested**: T2I outer markers include dispatch post-timing route copy/statistics whereas ordinary elapsed ends before them. Label instrumented dispatch wrapper or align endpoint_end to ordinary stop point; do not substitute marker span for ordinary endpoint throughput.
- **Pipeline code — pending**: Read existing query-partition Plan ownership/ready event/drain; no obvious owner lifetime hazard. List-partition control and BIGANN pipeline not yet available in inspected source, require later source/results audit.

T2I FP32 tie handling remains legacy candidate-position based; real-reference/set and route checks are required. BIGANN norm+dot integer range remains exactly representable in FP32; small-query API padding and physical threadblock tiles must remain separate in reporting. Attribute return statuses in T2I launch wrapper are not checked yet, so resource-request success must not be assumed from source alone.

## Blocking SIMT mainloop defect — confirmed by installed headers

This supersedes the initial “no new kernel blocker” static checkpoint for the original small-M SIMT configurations. Real smoke reported wrong outputs in both T2I BM8 and BIGANN BM4 despite different epilogues. Independent CPU examination establishes an invalid **thread-map/shared-storage combination in the operand-A mainloop**, before accumulator output. Failed output/timing is invalid and must not be used as low-utilization or poor-performance evidence; it does not show that small query tiles are intrinsically unsupported.

Installed primary source root: `/home/kec23008/third_party/cutlass-v3.9.2/include/cutlass/`.

| Header | Relevant installed lines | SHA256 |
|---|---|---|
|`gemm/threadblock/default_mma_core_simt.h`|315–331: A stripmined map `(BK,BM)` over all CTA threads and transposed shared iterator;358–374: lane dimensions and padding divisibility|`7de1d009e3f6eddfde47f72ee3aefe338ad387ca3f508c4cb269a5160ee7b746`|
|`transform/pitch_linear_thread_map.h`|104–114: rounded-up iteration count;141–144: initial thread coordinate;626–632: transpose|`b744d41d4998c313bc6881f71ece87165455cf5c095918a2c259711cd6b82173`|
|`gemm/threadblock/mma_base.h`|147–162: shared A allocation uses `BM+SmemPaddingA.row`, not expanded ThreadMap StorageShape;175–176: packed column-major layout|`b912b7b24e246d0b77428e83a86575143b1191b6334b5d30877498819a40fdb6`|
|`transform/threadblock/regular_tile_iterator_pitch_linear.h`|178–199: shared store iterates all thread accesses without logical-tile predicates|`1098ae3846e7812ec194a27cce48f699433dc7faadc62bc72c687519bc3d2e9e`|

For these FP32 RowMajor-A/ColumnMajor-B SIMT configurations with BK8, padding is4. A loader thread t maps to `(m=t/8, k=t%8)` and stores at element address `m+k*(BM+4)`. The rounded-up map gives one access even when the CTA has more threads than logical A elements.

- **T2I original BM8/BN128, WM8/WN32:**128 CTA threads but only8×8=64 A elements. Thread96 maps `(m12,k0)` and writes address12; thread1 maps valid `(m0,k1)` and writes the same address12. The CPU mapping enumerates28 distinct colliding addresses.
- **BIGANN original BM4/BN128, WM4/WN32:**128 threads but only4×8=32 A elements. Thread64 maps `(m8,k0)` and writes address8; thread1 maps valid `(m0,k1)` and writes address8. The CPU mapping enumerates56 distinct colliding addresses.

Predicated global loads do not repair this: excess rows may be zero-loaded yet their unpredicated shared stores still overwrite valid A values. In T2I they may instead read another valid global query row beyond the current CTA tile. Epilogue stripe guards and IteratorC.store cannot repair corrupted operands.

Minimal candidate corrections retain BK8 and reduce CTA warp count: BM8/BN128 with WM8/WN64 has64 threads; BM4/BN128 with WM4/WN128 has32 threads. BM16/BN128 with WM8/WN64 has128 threads. All three have zero out-of-logical-row stores and zero aliases in the CPU address proof, and satisfy the lane-padding divisibility checked here. Compilation plus full-score/key and real-output smoke are still required; this is not yet a measured correctness/performance result.

Merely increasing BK is insufficient: padding becomes32/BK and must divide both LaneM and LaneN. Old WM8/WN32 at BK16 has padding2 but LaneN4; old WM4/WN32 at BK32 has padding1 but LaneN4. These violate the installed static assertion. Preserve rejected builds rather than labeling their timings.

Reproducible CPU enumeration: `simt_shared_address_proof.py` and `simt_shared_address_proof.json` in this directory. No CUDA context or GPU workload was started by this reviewer. Root and both implementation agents received the alias proof and candidate corrections before renewed smoke.

## Updated pipeline/source checkpoint — 2026-11-20

T2I repaired small-M kernels passed recorded full-score checks (three configurations,74,367,638 scores each, zero absolute difference); independent CPU confirmation now passes270 saved outputs and90 route arrays. That closes the failed original tile path only for the repaired configurations and completed correctness evidence. Original failures remain invalid runs.

List partition preserves every original query/list group: allB queries are grouped, lists are partitioned by mutually exclusive modulo masks, and counts plus per-pair tile counts are masked consistently. Each part produces per-query top10, then the default stream waits for every part's done event before stacking and merging all per-part top10. Payload, group metadata, scratch and outputs remain referenced until final host answer. Serial/async of the same partition policy and part count allocate matching plan structures; query versus list partition have different scratch/reuse characteristics and must not be called equal-memory interventions without their ledgers. Actual completed pipeline result/overlap audit remains pending.

BIGANN revised source restores warp_dp+select256 in the dedicated tuning family; three slots retain independent buffers and completion events. Timed resident graphs retain32MiB perturbation; ordinary host-payload pipeline now has no artificial touch and includes its actual H2D/compute/D2H dependency chain and full drain. Profile endpoint markers are inside stream(), after graph preparation, so setup H2D no longer pollutes primary capture span. Cached graphs are no longer preceded by unconditional restaging. Optional pinned-ready supply is a separate control: full896 pinned payload allocation/precopy is recorded outside that control and must be added to the three-slot pinned-byte ledger when reporting total host memory. Its gains cannot substitute for the primary staging-inclusive result.

T2I endpoint markers now stop before diagnostic route-copy/statistics. Activity analyzer now verifies single-device capture and summary record counts, and applies identical window clipping to name-level sums and interval unions. Prior analyzer scope comments are closed.

Reviewed current source hashes:

- `t2i/bench.py`: `6903726679fc4a2f940bd4ccfe43288f3c401a1cf58d9ea1f366736815300b93`
- `bigann/bench.py`: `7aec5a5143cc69a62fc43e0ad57614e049435d7aa3d9203245ef7eb0bf75d16e`
- `activity/analyze_overlap.py`: `44c82e2cd3355cf0fc90091cc4b71f863b5c62c9225d30c8fc72f56a555c25be`
