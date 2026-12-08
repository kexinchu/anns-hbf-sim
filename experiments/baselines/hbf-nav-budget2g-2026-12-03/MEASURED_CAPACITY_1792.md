# 1792 MiB cache-capacity sensitivity

Four predeclared allocations completed the independent4096-query test, three repetitions each, on the remote A6000. The all-GPU supervisor recorded no foreign contexts during the sequence. It launched after a continuous60-second idle guard and a CPU activity check; the sequence ran December4,04:32:32–04:42:41 EST, including initialization, per-arm guards, warmup, validation and artifact writing.

The median sum of32 independently timed B128 full production requests was:

| Allocation | Code / graph / raw cache, MiB | Sum of batch-service times, ms |
|---|---:|---:|
| Code-heavy |1664 /128 /0|17377.432|
| Navigation-heavy |128 /1664 /0|22562.062|
| Raw-heavy |128 /128 /1536|21868.780|
| Ordinary joint frequency/byte greedy |1792 /0 /0|17033.261|

Every repetition met the frozen strict-ID recall threshold: observed recall ranged from0.972485 to0.972852. All shared-device peaks were2,059,274,752 bytes, within the1984 MiB allocator cap; the maximum sampled device-memory delta above the initial CUDA context was2,074,083,328 bytes, below2 GiB. Maximum pinned-host residency was8,189,640,704 bytes, below16 GiB. Physical sampling is not proof of every unobserved instantaneous allocation. Independent remote candidate/FP64 auditing completed all96 batches per arm: zero top10-set mismatches, candidate GT coverage equaled answer recall in every batch, and six internal-order-only disagreements per arm were retained in the audit records.

The ordinary joint allocation is the fastest of these four measured1792 MiB configurations. The earlier1536 MiB finding that code-heavy beat ordinary joint therefore does not establish a general advantage at the full allowed device budget. The two capacity studies used different clean time windows, so their differences are not an interleaved paired causal estimate. The1792 MiB placements were declared before this test and ranked solely from the same frozen training traces.

Timing remains a measured A6000 plus CPU/PCIe endpoint result. Each batch includes query input, navigation, candidate handling, host lookup/gather, transfers, exact refinement/selection and result return. Post-output correctness auditing and artifact I/O are outside each service interval. The sum is not continuous4096-query loop wall time or throughput; graph navigation remains a mixture of GPU execution and host-mapped access stalls. No HBF end-to-end latency is inferred.

Evidence: [remote-produced aggregate](evidence/capacity1792-test/aggregate.json). Remote full outputs are `/dev/shm/hbf-nav-budget2g-kec23008-20261203/capacity1792-test-{code_heavy,nav_heavy,raw_heavy,joint_ordinary_greedy}-001`, with the sequence summary in `capacity1792-test-sequence-001` and all-GPU guard log in `capacity1792-clean-window-003`. These outputs and independent audits are durably archived under `/home/kec23008/hbf-nav-budget2g-persistent-2026-12-04-004`; candidate NPZ files are losslessly compressed with decompressed SHA verification. The archive manifest SHA256 is `b816debf9792a0146432c36869b195dca3fd4e76e7078c08126ce05868969e0a`.
