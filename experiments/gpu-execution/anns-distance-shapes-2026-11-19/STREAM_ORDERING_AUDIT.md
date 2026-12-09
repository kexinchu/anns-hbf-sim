# BIGANN stream ordering failure and scope

The failed `bigann-main` experiment is retained. It is invalid performance evidence until rerun with explicit stream ordering. This finding concerns benchmark correctness, not the ANNS algorithm or device bottleneck.

## Reproduction

`debug_bigann_q129.py` independently loaded the same staged 20,000 candidate records, query, IDs and old reference. CPU packed L2+ID keys match the old reference. Its first standalone query 129 `fused256` returned ten zeros, although subsequently inspected device X/query/IDs matched the host. The mixed-method 128→129 sequence reproduced wrong fused/grouped answers while some intervening methods passed. A successful later method does not validate earlier stream ordering.

`debug_bigann_stream.py`, recorded in `stream_diagnosis.json`, then measured actual stream pointers immediately after wrapper preparation:

- Caller current stream: 0.
- Intended nonblocking stream and cuBLAS stream: 94916301884976.
- Without intervention, first query 128 `fused256` returned ten zeros.
- After explicitly restoring `stream.use()`, all 16 checks (128, 129, 128, 129 × fused256/grouped_f32/batched_f32/batched_f16) matched old reference keys.

The original wrapper line 124 used `with self.stream: dp=cp.empty(...)`. On the installed CuPy, exiting that context restores stream 0 when the caller had selected a stream through `.use()`. Subsequent implicit RawKernel/CuPy launches used stream 0 while explicit H2D, BLAS and D2H used the intended nonblocking stream. There was no ordering dependency. This can both race data and omit implicit launches from capture on the intended stream. Correct answers from some calls therefore do not establish valid graph timing.

## Narrow fix and verification

`prepare` now saves `cp.cuda.get_current_stream()`, selects its allocation stream with `.use()`, and restores the saved stream in `finally`. It does not rely on a new context-stack entry. The parent separately hardened benchmark entry points and reference copies with explicit stream scope.

- Preserved wrapper `grouped_blas.pre_stream_fix.py`: SHA256 `85e79f1c5bf4a7853c40680780436e10c68a1e320aa7487eea072c97c1222558`.
- Fixed wrapper `grouped_blas.py`: SHA256 `a2baf726fac63e27f328d55710bf6702e03bbd83df55aac908ad2e20cd0ab95d`.
- `test_grouped_stream_preservation.py` ran a short GPU1 correctness test only; `GROUPED_STREAM_FIX_TEST.json` records PASS for null caller, worker selected through `.use()`, another stream selected through `.use()`, and nested other-stream context. Current pointer remained unchanged in all cases; grouped and bucketed small integer FP32 GEMMs matched CPU exactly.
- Full benchmark and full edge reruns remain parent-owned; this short test is not their substitute.

## Impact boundary

T2I `t2i/run.py` runs ordinary work on default stream 0 and constructs `GroupedBlas(Stream.null)`. Its preparation returns to the same stream. Graph dispatch occurs inside `with stream`, explicitly changes the cuBLAS handle stream, and performs no preparation inside that graph region. It resets the handle to null afterward. `run_fast.py` constructs metadata itself and does not call `prepare`; its graph and `stage_driver.py` similarly bind all launches and BLAS to the selected stream. Static review found no trigger for this specific bug in these T2I paths; this finding does not invalidate their already recorded results. Their original wrapper hashes must remain unchanged in their evidence records.

The union benchmark does not call `prepare`, so it lacks this specific trigger. Explicit stream scopes still strengthen its independence from incidental current-stream state. The earlier edge script did call `prepare`; default-stream readback/synchronization can hide ordering errors, so its earlier PASS alone cannot certify the failed main's nonblocking path. The parent is rerunning edge correctness after the fix.

Scope: direct reproduction and narrow fix on the actual cloudsys02 environment. No claim that all possible concurrency bugs or all CuPy versions share this behavior. No device performance experiment was run by this audit.
