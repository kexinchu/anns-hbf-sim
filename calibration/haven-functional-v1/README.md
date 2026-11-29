# HAVEN comparison: packed candidate functional boundary

This is an incremental functional adapter, not a reproduced HAVEN accelerator, measured ANNS performance, or full IVF-PQ search. No timing parameter is fitted. Existing calibration gates remain closed.

The paper named HEAVEN in the task is [HAVEN v1](https://arxiv.org/html/2603.01175v1). Table 3 supplies dimensions/types: BIGANN 128×8-bit, SPACEV 100×8-bit, Wiki 768×32-bit. Section 3.1 puts reranking near HBF; Table 2 describes 32 MACs and a 256-point sorter. That is a different dataflow from fetching vectors into GPU memory. A parameter simulation must explicitly model candidate/query ingress, media fetch, compute/selection, and result egress. It cannot substitute OCP link bandwidth for the internal NSP path.

## Newly tested path

Candidate IDs → packed byte intervals → deduplicated 4KiB pages → real EventLab HostDriver/DeviceDriver reads and parent completion → sidecar byte reconstruction → exact CPU squared-L2 top-k.

The existing `anns_loop.cpp` fixture uses a 128B vector that divides 4096. It does not cover the cross-page cases of 100B or 3072B vectors. This new adapter covers those layouts without changing that fixture or claiming to integrate NSP. The full dataset is NOT loaded: each test has 96 synthetic vectors and nine fixed candidate IDs. A candidate list is supplied, not produced by IVF-PQ. This establishes exact reranking over candidates, not Recall@100 over the full database.

Independent oracles enumerate each requested byte to obtain the page set and score directly from original vectors. The adapter instead splits intervals and reconstructs vectors from completed pages. EventLab validates symbolic content, while the sidecar validates real bytes; EventLab does NOT transport those bytes. Page reads use existing `payload-v3`, QD4, paper-component topology and nominal sense; their times are intentionally not used for HAVEN performance comparison. Query order is single-shot, with an initially cold cache. Page deduplication is an explicit host-adapter policy, not attributed to HAVEN.

## Next required boundary

Before comparing HAVEN performance: freeze raw-vector versus near-storage paths separately; determine whether MAC count is shared or replicated, arithmetic precision, query fanout, queue admission, sorter handling for candidate counts above 256, HBF stack count/mapping and timing boundaries. Unspecified values must be sensitivity parameters, not guessed paper facts. OCP conformance and paper reproduction are separate gates. No HDL implementation is required; a parameter or gem5 model may implement these resources once their assumptions are explicit.

Fit/validation: no fit data and no fit performed. These are development fixtures, not untouched calibration holdouts. Future tuning must use a different training manifest and new held-out workloads. Real HBM/HBF validation remains unavailable; A6000 is only functional CUDA/GDDR6 evidence.

Reproduce:
```
python3 tests/haven_functional.py build/turnover_probe /tmp/haven-functional
```

## Run evidence (2026-11-29)

Three synthetic loops pass: BIGANN shape 3 pages / 0 cross-page candidates; SPACEV shape 3 pages / 2 cross-page candidates; Wiki shape 11 pages / 5 cross-page candidates. All exact top-k scores and IDs match. Added 500 deterministic random byte-mapping oracles and 39 negative cases (invalid IDs/query, missing/truncated pages, missing/duplicate completions). This is scoped development coverage; it does not establish reset/retry behavior for the new adapter or full finite-frame CUDA integration.

Prior commit CI `741b679` succeeded: https://github.com/kexinchu/anns-hbf-sim/actions/runs/45508682639 . This does not certify this revision's CI. The original temporary executable was absent after the environment changed; the successful evidence uses a fresh CHECK-mode build of the current sources, whose binary hash is recorded in the verdict.
