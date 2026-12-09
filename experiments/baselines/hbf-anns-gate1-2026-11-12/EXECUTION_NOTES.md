# Execution corrections and scope

- kexin-server was unreachable (`No route to host`); cloudsys01 and cloudsys02
  were reached after sandbox network access was enabled. No external process
  was interrupted. GPU0 on cloudsys01 was idle; GPU1 was in use and is excluded.
- cloudsys02 Python cuVS 26.02 has no IVF-RaBitQ binding. cloudsys01 has an
  existing compiled bridge to official cuVS 26.10 C++ PQ/RaBitQ APIs. Its native
  input is normalized LAION-2M, 512D, with disjoint 256 tune, 256 validation,
  and 1,024 test queries and existing exact ground truth. The 4.096GB raw corpus
  fits the available 48GiB A6000. This cannot validate an above-HBM deployment.
- The inherited bridge's 2GiB limit caused a full-probe RaBitQ search to fail
  with `Exceeded memory limit`. Retry explicitly initializes its existing RMM
  budget entry point with 16GiB, while reporting actual allocation. The first
  attempt is diagnostic, not a failed algorithm or final quality result.
- Native top-512 output order is checked and sorted by returned compressed
  distance before taking prefixes. The first attempt did not check this and
  is excluded. This is an API correctness check, not changed ANN semantics.
- An independent CPU FP64 exhaustive scan of tune query 0 matched the existing
  LAION ground-truth top ten IDs and distances. Full test truth is reused, not
  independently recomputed for every query in this run.
- The first local composition allowed a static cache to be selected on the
  same calibration requests that trained it. Its calibration objective was
  optimistic and selected poor generalizers. Preserve only its diagnostic
  audit/selection snapshots. Final local static-cache selection uses
  leave-one-query-out calibration cache training and all calibration requests
  to train the evaluation cache. No evaluation quality threshold is changed.
- Screening uses a deterministic scalar PQ reconstruction-error radius, not
  RaBitQ-SSD's probabilistic bounds and not a reproduction of Lychee. These
  missing strong implementations remain explicit qualification gaps.
