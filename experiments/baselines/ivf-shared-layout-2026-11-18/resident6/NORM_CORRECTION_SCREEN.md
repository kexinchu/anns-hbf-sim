# 4B PQ + 2B norm correction: bounded baseline screen

Decision: stop the proposed additive correction with coefficient 1. The tiny matched remote screen gives a clear negative result. This does not rule out all trained scalar decoders or multiscale quantization, and makes no novelty claim.

Let `u=q-c`, `r=x-c`, `h=PQ(r)`, `e=r-h`, and `Delta=||r||²-||h||²`. Then

```
ADC - true_distance = 2 u·e - Delta
(ADC + Delta) - true_distance = 2 u·e
Delta = 2 h·e + ||e||²
```

Removing one algebraic error term does not necessarily reduce their sum: the two errors can cancel. For the limiting near-neighbor case `q=x`, the ordinary ADC error is `||e||²`; the corrected error is `2r·e`. Exact residual norms do not repair directional error or guarantee better neighbor ranking. The correction can even produce negative approximate squared distances for some inputs.

For a fitted coefficient alpha, squared-distance MSE minimization would give `alpha=E[Delta*(true-ADC)]/E[Delta²]` without an intercept, with expectations over a specified independent training-pair distribution. Random-pair distance calibration need not improve nearest-neighbor ranking. No coefficient was fitted or selected in this screen; alpha 0 remains the original baseline.

## Primary precedents and distinctions

- [Jégou, Douze, Schmid, Product Quantization for Nearest Neighbor Search, TPAMI 2011, §III-C](https://paper-notes.zhjwpku.com/assets/pdfs/Product_Quantization_for_Nearest_Neighbor_Search.pdf) studies a different correction: conditional average reconstruction distortion stored per codeword. It reduces bias but increases variance in their SIFT study, and their corrected estimator performs worse for nearest-neighbor ranking. This supports testing ranking directly, not assuming an unbiased distance estimator is preferable. The linked PDF is a mirror of the authors' HAL postprint; the HAL endpoint was access-blocked during inspection.
- [Wu et al., Multiscale Quantization for Fast Similarity Search, NIPS 2017](https://proceedings.neurips.cc/paper/2017/file/b6617980ce90f637e68c3ebe8b9be745-Paper.pdf) explicitly treats coarse residual norm variability. It quantizes direction and residual scale, rescales reconstructed vectors, and jointly trains parameters. Thus both norm and dot-product terms change. It is an established stronger scale-based method, not equivalent to adding true norm minus reconstructed norm to unchanged PQ scores. Its grouping by discrete scale can avoid a per-vector scalar plane at the price of physical reordering and associated metadata.
- [Dai et al., Norm-Explicit Quantization, AAAI 2020](https://arxiv.org/pdf/1911.04654) targets maximum inner-product search. Its norm/direction rationale does not establish a benefit for the unchanged-code additive correction in residual L2 search.
- [Faiss AdditiveQuantizer documentation](https://faiss.ai/cpp_api/struct/structfaiss_1_1AdditiveQuantizer.html) exposes stored/quantized norm variants for LUT search. Those are not evidence that replacing a PQ reconstruction norm with the original vector norm improves recall; the norm's mathematical role and representation must be matched.

## Remote discriminating pilot

Executed on kexin-server only, one CPU thread, 33.23 seconds total. No GPU, corpus rewrite, 2GB plane build, or confirmation access. Source `norm_correction_pilot.py`, SHA256 `1d3064fd6ade39153702b33d828496e18640144d36b56c8dfdce16197baf6bc8`.

The existing fixed16 validation IDs and their full 317-cell routed universes were used. Original stored 4B codes, IMI partition, codebook, raw records, original-ID exact rerank tie rule, and route universe were preserved. Original 4B outputs were asserted equal to the completed clean2000 validation. The frozen 65536 base training IDs were inventoried and hashed only; no calibration was fit. The 128-query earlier screen remains available but was unnecessary for this small rejection test.

| Score | R20k mean recall | R50k mean recall | R200k mean recall |
|---|---:|---:|---:|
| Original 4B ADC | .96250 | .98125 | .98750 |
| ADC + exact Delta | .80000 | .93125 | .98125 |
| ADC + BF16 Delta | .80000 | .93125 | .98125 |
| ADC − BF16 Delta, sign diagnostic only | .55000 | .79375 | .94375 |

At R50k, the fraction of queries with recall at least .9 fell from 1.0 to .8125 with the proposed positive correction. Mean per-query true-neighbor score RMSE increased from 16016.44 to 39569.44. These are validation diagnostics, not population estimates or a quality gate.

Observed Delta ranged from −14929.08 to 145827.44, so naive FP16 storage can overflow. BF16 round-to-nearest-even stayed finite; exact and BF16 correction produced identical recall here. Thus the failure is not explained by scalar storage precision. A trained scaled int16 encoding might reduce numerical error but cannot cure the demonstrated exact-correction ranking problem.

Hypothetical storage is 4GB code plane + 2GB scalar plane at 1B vectors, plus metadata/workspace. LUTs remain 8×16 entries, but 6 bytes per scanned vector must still be read and an extra scalar decoded/added. The pilot computed correction from raw records solely to screen quality: it measured neither resident scalar-plane performance nor native ADC/selection time. No full build is justified by these results.

Remote evidence: `/home/kexin/ivf-shared-layout-2026-11-18/resident6/norm_correction/results.json` and `resident6/norm_correction_pilot.log`.
