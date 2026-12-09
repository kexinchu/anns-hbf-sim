# Official IVF-PQ control: evidence ledger

All runs are on cloudsys01 A6000. Dataset is32M original LAION vectors, original query rows4096:4608 for calibration, strict original FP32 squared-L2 GT. No test rows have been used in these IVF experiments. Candidate generation and final exact-L2 refinement are distinguished.

## Completed L2-candidate measurements

Official cuVS26.10, PQ32, R2048, B128, same exact refinement:

| nlist | nprobe | Calibration recall | Status |
|---:|---:|---:|---|
|65536|256|0.1130859375|Three repetitions; fails quality|
|65536|2048|0.1361328125|Diagnostic; fails quality|
|65536|8192|0.1361328125|Diagnostic; fails quality|
|16384|2048|0.0873046875|Diagnostic; fails quality|

These are **not** evidence that the strongest compatible IVF-PQ system fails. Official inner-product candidate generation, with unchanged original-L2 final ranking and GT, improves PQ32/16384 recall to approximately0.7504 at nprobe2048/R2048 and0.8695 at nprobe4096/R8192. These points still fail the quality threshold. Both L2/PQ48 and IP/PQ48/16384 have offline checkpoints; their fresh serving/search qualification is pending the exclusive graph timing window. No endpoint ranking should use diagnostic host times, which include CPU checks and overlap other offline jobs.

## Independent localization

- Candidate GT coverage equals final recall. Independent FP64 reranking of every saved candidate in the512-query diagnostic matches the final top10; GPU exact scores agree with CPU within floating-point tolerance.
- All320 GT IDs in a32-query coarse audit are present in their inferred nearest-centroid **actual stored lists**, verified with official list-ID export.
- Changing nprobe2048 to8192 changes candidate sets; it is not a completely ignored parameter. Mean overlap is about2039/2048 candidates.
- For1289 sampled GT/returned vectors, official fresh transform codes equal the actual stored/unpacked codes byte-for-byte.
- The rotation matrix is identity. Decoding centroid plus PQ residual reproduces official approximate squared-L2 scores within3.26e-7. Thus the distortion is in this compressed distance representation, not an ID, rotation, decoder, or rerank implementation error.
- Independent reconstruction audit found median squared reconstruction error about0.143 for GT vectors and0.441 for returned candidates; decoded-vector squared norm median about0.498 versus original norms near1. This motivates the existing official inner-product candidate capability as a necessary stronger control; it is not a novelty claim.

Remote evidence is under `/home/kec23008/hbf-nav-budget2g-2026-12-03/ivfpq32m/`, especially `diag-n65536-p8192-r2048-001`, `interface-probe-001`, and `decode-export-001`.

## Interface and memory checks

`DeviceTensorView.centers` exposes element strides `[520,1]` through a CUDA Array Interface that expects byte strides; the first diagnostic export failed with a misaligned-address error and remains preserved. The continuous `centers_padded.copy_to_host()` export succeeds. Actual search outputs are a different class, `pylibraft.device_ndarray`, with contiguous strides; CUDA Array Interface copies match official host copies exactly. The failed centroid diagnostic is not a search failure.

Fresh resident-index load current allocations: PQ32/16384 about1.360GB; PQ32/65536 about1.594GB. Serving uses a1984MiB routed-allocation cap plus a sampled2GiB physical-allocation delta gate. The64MiB difference is reserved for library allocations. Sampling is not proof of every transient untracked peak. PQ48/16384 offline current allocation is1.877GB; its remaining serving workspace must still pass actual checks.

Pinned source reuse is guarded by a copy-completion event before host refill. A B128/R1024, four-chunk real-vector gate passes full GPU/CPU packed ordering and exact-distance comparison. CUDA event spans and CPU-fed endpoint times are not HBF latency measurements.
