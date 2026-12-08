# 32M reference ground truth completed

Remote cloudsys01 sequence completed2026-12-04T00:14:05Z, exit0. All training0:4096, calibration4096:4608 and test4608:8704 consumer validations passed. No ANN configuration was evaluated against held-out labels during GT construction.

Primary directory: `/dev/shm/hbf-nav-budget2g-kec23008-20261203/gt32m_cuvs/` on cloudsys01. IDs: `strict_gt_ids_8704.npy`, int64[8704,10], rows are original global query IDs. Small final labels and manifests are also backed up under `/home/kec23008/hbf-nav-budget2g-2026-12-03/gt32m-evidence/`. Large source/candidate artifacts remain volatile and must not be assumed persistent across reboot.

The official cuVS26.10 FP32 brute-force scan covered every32M database vector for all8704 queries, using FP32 inputs and NVIDIA_TF32_OVERRIDE=0. FP64 directly reranked each query's100 candidates. Three flagged wide-boundary-tie queries received a complete32M direct FP64 scan; none changed IDs. Other queries are not full-corpus FP64 certified. The audit tolerance is not a proven numerical exclusion bound.

Offline scan duration95.979s; scan plus candidate rerank build stage100.301s. Full-corpus three-query CPU FP64 audit406.688s. These exclude source hashing and consumer validation time and are not ANNS performance measurements. Offline sampled total GPU peak1,577,058,304B, context delta279,969,792B;250ms sampling is a lower bound on peak, not allocator-exact or2GiB serving-compliance evidence. GPU0 was released before CPU auditing and reassigned by root.

SHA256:

```
base32M: a2a7136cd2995ea58d3ee18c1e8dbf379e7300e373f2ea4731bab297803d7b4b
original query10k: 03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b
gt_manifest.json: 0497268ec392ba921cf50e11cef48f88595b5d1b428f939b1a8f0e0b62f59d2e
strict_gt_ids_8704.npy: 06c07a418828042c98906f2fcb21234e505c16ced271ee2fef2077dff6b71599
strict_gt_distances_8704.npy: 326fd886c51979676fed60b9eddfa6f238e09d1816ba364b9a0c5a21cf8e3447
```

The earlier `gt32m/` legacy Faiss attempt is incomplete and invalid for consumption. It was stopped after a bounded initialization wait with no completed block. Logs and partial artifacts were retained. A no-JIT diagnostic allocation error is inconclusive and not hardware-failure evidence. Official-cuVS replacement first passed a real8192×8 tiny CPU FP32/FP64 validation with identical top100 sets and maximum absolute distance discrepancy5.51e-7.

Local metadata and completed validation log are in `gt-evidence/`. No experiments or numerical data analysis were run on the local computer.
