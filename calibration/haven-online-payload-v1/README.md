# Real-byte reranking on the online EventLab path

This increment connects the previous separate functional checks: candidate IDs are mapped to unique packed-vector pages; finite query-slot and global page-QD admission issue live HostDriver reads; successful logical completions deliver the corresponding sidecar bytes; compute reconstructs each candidate and calculates squared L2; sort runs a 256-entry multi-pass bitonic network; egress publishes actual score/ID pairs. Pages are released with the query slot, and the probe checks that every payload map is empty at termination.

The C++ implementation does not call the Python adapter or sort. The Python test independently enumerates every byte to derive the necessary pages and computes reference distances directly from original synthetic vectors before full sorting. This checks both page/data association and the comparator implementation in the integrated path.

## Evidence scope

Layouts: 128-byte uint8, 100-byte uint8 and 3072-byte float32. Each layout has a seven-candidate query concurrent with a 257-candidate query, so tests include cross-page vectors, shared pages across queries, and a candidate count beyond the sorter width. Results use deterministic score/ID tie ordering, k=min(100,n), and match exactly. Float fixtures contain small integral values; native float32 storage and double accumulation do NOT validate arbitrary IEEE rounding or the paper's unspecified arithmetic precision. No real dataset recall is claimed.

Actual-path negative faults: `HAVEN_PAYLOAD_FAULT=drop` suppresses byte delivery and must fail before producing a complete result; `wrong_page` copies a different backing page while preserving successful protocol tokens and must be rejected by the independent output oracle. This explicitly demonstrates why symbolic protocol success alone cannot establish byte correctness. Unknown layouts and duplicate candidates are rejected. Test-only faults are scoped to the probe.

## Boundaries retained

EventLab still transports symbolic content. The sidecar copies bytes at the completion callback; there is no physical wire payload/ECC-bit model or CUDA device frame transfer here. Per-query gathered pages are retained until egress; this is bounded by fixture geometry/candidate limits, not an independently capacity-limited SRAM/frame-cache design. Dataset generation is 1024 synthetic vectors; no IVF-PQ candidate production is implemented in this probe.

Geometry, admission, stage reservation policy and synthetic costs remain those of `haven-online-v1`. Sort reservation charges 36000 ps per required pass; the pass count is independently checked, but the per-pass cost remains an uncalibrated fixture parameter. CPU work is performed at stage completion without being used as virtual duration. This change establishes data dependency and functional output, not accurate latency. Failure/reset recovery through these new stages, finite GPU frames and complete HAVEN parameter/curve matching remain required. No fitting is performed; performance stays disabled.

Reproduce:
```
python3 tests/haven_online_payload.py build/haven_online_probe /tmp/haven-payload
```

## Host validation budget and preserved failures

The initial Linux full-library ASan/UBSan run timed out at 120 host seconds on the normal Wiki case. It is invalid, recorded in `sanitizer-timeout.json`, and supplies no timing result. Subsequent subprocess budgets are 300 host seconds, with partial-output/status capture on timeout; the whole CTest has an 1800-second bound and CI has a 60-minute host budget. These are execution budgets for instrumentation-heavy validation, not changes to virtual time, input size, numerical checks, or the existing steady-state criterion. The final probe wrapper is compiled with `-O1` under ASan/UBSan while reusing the instrumented EventLab library.

`local/` preserves the initial functional result before pass-count-aware reservations; `final/` records the corrected reservation model. Neither is used to fit a timing parameter.

Final result: all three layouts and eight negative checks pass locally and under full-library ASan/UBSan. Nine normal/fault event traces are byte-identical across the two builds. Related scheduler/selection/resource CTests pass 3/3. These cross-build checks establish implementation consistency, not independent physical timing accuracy.
