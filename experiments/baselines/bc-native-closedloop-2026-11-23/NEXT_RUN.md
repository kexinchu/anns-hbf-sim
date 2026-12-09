# Resume the actual native comparison

This file was prepared as a handoff before destination approval. **The user has now explicitly answered “授权在 cloudsys01 测试”; the transfer/testing scope is authorized.** See EXECUTION_STATUS.md. This is not a completed performance result. The earlier cloudsys02-only destination block is evidence history and must not cause another permission request.

## Current hosts and data

- Source/build host: `cloudsys02.engr.uconn.edu`, user `kec23008`, root `/home/kec23008/bc-native-closedloop-20261123`. Its disk is rotational; no timing there is an SSD result.
- SSD host: `cloudsys01.engr.uconn.edu`, same user. CPU Xeon Gold6338, Ubuntu22.04/glibc2.35; NVMe SOLIDIGM SSDPFKNU010TZ, `/dev/nvme0n1p4` mounted `/mnt/nvme-pg`.
- Isolated SSD root prepared: `/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123`. Do not alter unrelated directories.
- Root runner and public query bundle were already copied to `cloudsys01:/home/kec23008/bc-native-closedloop-20261123/` before the later index-transfer rejection. Common data `data/{tune,test,cachetrain,profile}.{fbin,truth}` and matching qids/manifest exist there. No derived index was transferred after rejection and no formal SSD run was performed.
- The common `monitor_native.py` uses `/home/kec23008/bc-native-closedloop-20261123/measurement.lock`; every copy, probe and measured run must cooperate with that lock.
- Source common `data/base.fbin` has1M×128 float32 values,512000008 bytes. Query splits/truth are frozen in `DATA_MANIFEST.json`; original vector payload identity is in `LOCAL_DATA_IDENTITY.json`.

## Deploy only after explicit destination approval

Read each branch READY_RUN.md; they contain exact binary, library, index and adapter paths. Use its artifact manifest rather than guessing filenames or copying build/intermediate files onto SSD. Source binaries/indices remain preserved on02. Same-server runtime libraries go on HDD or designated home runtime directory, not into measured data-I/O paths accidentally.

- AiSAQ source: `aisaq/{bin,indexes,run_case.py}`; layouts `indexes/{full,compact,auto}/sift`. Fullinline4.096GB; compact andauto each819MB plus their specificPQ/metadata. Shared MKL bundle source02 `shared-mkl2025-runtime.tar.gz`, local `/tmp/bc-shared-mkl2025-runtime.tar.gz` (~178MB).
- Page-search source and exact bundle mapping: `pagesearch/READY_RUN.md`. Main page index819MB; all three navigators pluspartition/meta make about1.1GB. Preserve officialStarling versusC5 executable identity.
- PipeANN source and exact bundle mapping: `pipeann/READY_RUN.md`. Current raw index+PQ about816MiB; navigation/alternate code files add capacity. Do not silently load old-format dyn-beam graphs with new-format binaries.

Recheck `df -B1` immediately before transfer. Keep at least5GiB free and total active project SSD files within approximately8GB. All layouts/code variants may approach this bound: stage AiSAQ fullinline separately when necessary rather than filling the SSD. Only remove a disposable copy created by this experiment after its hash and retained02 source are verified; never delete other user data. Hash source/destination and save transfer manifests. Do not rerun index construction on nearly-full01.

## Required preflight before tuning

1. Re-read the user reply to the destination question. If approved, deployment and native tests are authorized; no repeated permission question for the same scope.
2. Verify all runtime libraries and binary CPU compatibility, reader O_DIRECT backend, completion lengths, kernel I/O support. Test profiles are32queries; these are functional/trace diagnostics, not configuration selection.
3. PipeANN: use `BC_SQPOLL_POLICY=affinity` and record actual SQ-thread CPUs; `off` is a separate resource-fair control. `upstream` unrestricted poll threads are not a same-CPU-budget result. Kernel poll CPU is outside GNU-time process CPU, so record that limit explicitly.
4. Use same worker CPU allocation (explicit `--cpus32-39` on all adapters). Concurrency1 and8; keep total allowed CPU set common within each comparison. OMP/MKL/OpenBLAS settings and all native auxiliary threads must be recorded.
5. Verify profile IDs and direct raw distances against exact truth, source/measurement output equivalence, and sampler overhead. Some legacy profile artifacts precede final wrapper-clock patches; use final binaries/manifests and distinguish versions.
6. Measure actual full-process high-water RSS under256/512MiB candidate caps, including node/PQ caches, navigator, scratch, query outputs and libraries. Monitor reports observed feasibility, not hard cgroup enforcement. No swap or uncharged OS page-cache substitute for direct I/O.

## Tune, freeze, then test

- Read COMPARISON_CONTRACT.md plus each TUNING_GRID.json. Start with feasible memory configurations and find L/width around95%/99% recall on tune256. Allocate remaining memory to native legal caches/navigation/code options; no forcing AiSAQDRAM-free or keeping all baselines at weak1% navigation defaults.
- One L/configuration per fresh process; normal main runs execute512 disjoint cachetrain queries with exactly the same native configuration before timing. `--cold` skips warmup but does not promise cold device caches.
- Select configurations using tuning only; write a selection manifest before running test1024. A target missed on test is a failure, not permission to retune on test.
- Serialize and interleave methods/repeats on the same NVMe. Exclude trace-heavy binaries from formal timing. Preserve raw per-query outputs, actual successful request bytes, meaningful method-specific wait stages and trace provenance. Native n_hops values are not mutually interchangeable.
- Distinguish loaded-index native whole-query wall QPS from index-load-inclusive command elapsed time and from online queue-inclusive SLOs. No HBF/GPU extrapolation or uncalibrated simulation.
- Initial significance threshold >=10% matched-quality/budget throughput difference beyond repeated-run noise. A cheaper existing composition closes the corresponding new-mechanism motivation. Missing code/cache combinations or instrumentation gaps must remain explicit, not be called proof of irreducibility.

The user asked for actual completed comparison, not another plan. This handoff exists only because the concrete SSD index deployment was rejected pending destination authorization. Complete the measurements after that dependency resolves; do not present this preparation as the requested conclusion.
