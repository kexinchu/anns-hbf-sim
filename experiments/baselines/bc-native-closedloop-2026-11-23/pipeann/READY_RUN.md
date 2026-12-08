# Ready native PipeANN comparison inputs

2026-11-23. **Prepared and functionally checked on cloudsys02. User subsequently explicitly authorized public SIFT indices/runtime transfer and CPU/NVMe comparison on cloudsys01. Deployment resumed only after that authorization; initial probes are correctness/resource checks, not the final comparison.**

## Frozen inputs and executables

Remote preparation root: `/home/kec23008/bc-native-closedloop-20261123/pipeann` on cloudsys02.

| Bundle | Bytes / SHA256 |
|---|---|
| `pipeann-index-bundle.tar` | 1,144,412,160 B; `c191c20b16fca338b6aa66cc4cc04ebbb811b761902c5c9d1eb96175c0e5f48e` |
| `pipeann-runtime-bundle.tar.gz` | SHA256 `b3db65ab73b26e95a041dbb1577ec512d2cc7654493f773f63592dd958def723` |

The index archive contains one current-format raw graph, PQ32 navigation, native RaBitQ1/4/8 navigation, native RaBitQ8 memory graphs at 1% and 10% sampling, relative-link variants and full hashes. Regular files total 1,144,207,557 B. Graph bytes are **shared**, not copied for each variant. Do not transfer with a symlink-dereferencing recursive copy: preserve the tar archive's relative links. Stage the archive on host home storage, then extract under the common lock into the isolated NVMe directory to avoid doubling temporary NVMe footprint.

The runtime archive contains `search_disk_index_timing`, `search_disk_index_instrumented`, `run_case.py`, shared-library dependencies, `ldd.txt`, and `RUNTIME_MANIFEST.json`. Both executables use the same official source, compiler and driver controls. The timing binary retains pristine graph traversal; the instrumented binary adds counters and opt-in causal events. Both include optional own-CPU-mask SQPOLL affinity/off control, with upstream behavior available when unset. ABI: Ubuntu22.04/glibc2.35; CPU: Xeon Gold6338, AVX512+VPOPCNTDQ. Parent verified the intended SSD host has matching CPU/ABI.

After authorization, extract runtime under `/home/kec23008/bc-native-closedloop-20261123/runtimes/pipeann/`, index under `/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/`. Validate every regular-file hash and relative-link target from the manifests before measuring. The parent's shared data and monitor already define query splits and `measurement.lock`.

## Probe command, after transfer approval

Example resource/correctness probe, **not configuration selection or final performance evidence**:

```sh
python3 /home/kec23008/bc-native-closedloop-20261123/runtimes/pipeann/run_case.py \
  --output /home/kec23008/bc-native-closedloop-20261123/runs/pipe-probe-pq-nav1 \
  --index /mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/variants/pq-nav1/index \
  --split profile --kind timing --threads 8 --cpus 32-39 \
  --mode 2 --nbr-type pq --width 8 --L 100 --mem-L 10 \
  --budget-mib 256 --sqpoll affinity
```

The parent monitor holds the common cooperative lock. The command runs the full 512-query independent cache-training warmup at the same parameters, followed by the selected native query batch. Search QPS excludes load, warmup and file output; launch-to-exit is separately recorded. No open-loop arrival-queue claim is made. A memory cap is measured and checked, not physically enforced. Failed peak-RSS checks make that point infeasible at the requested budget.

`--sqpoll off` is a separate legal control, not a silent replacement for native polling. `--cold` skips workload warmup but does not claim empty device caches. `--kind instrumented --trace-limit 32` obtains causal events for a separately labeled diagnostic run. Never use the detailed-trace time as native timing performance. The adapter's P99 uses linear interpolation at `0.99*(N-1)`, matching the parent comparison contract.

## Staged tuning proposal for the coordinator

1. Establish footprint/quality feasibility on `profile` for every candidate representation/navigation allocation at 8 threads. Include peak process RSS, scratch pools, navigation representation, loaded query/truth arrays and driver overhead. Code-file sizes alone do not establish resident memory. Check 256/512 MiB caps separately; reject over-cap points without weakening the comparator budget.
2. On the 256-query `tune` split only, compare native beam (`mode=0`) and adaptive pipe (`mode=2`), navigation `{none,1%,10%}`, representations `{PQ32,RaBitQ1,RaBitQ4,RaBitQ8}`, and compatible search L/width. A reasonable coarse starting grid is L `{40,80,160}`, width `{4,16,32}`, navigation `mem_L=10` when enabled; refine L near actual Recall@10 targets 0.95/0.99 and test `mem_L=4/20` around competitive navigation configurations. This is a proposal, not executed tuning or a claim of global optimality. Infeasible memory points are excluded before ranking.
3. Compare affinity-constrained SQPOLL and non-SQPOLL on the competitive native configurations. All user workers and SQ threads must share the same allowed physical cores. Record ring setup flags/CPU assignments and the monitor's process/device counters; process CPU alone does not count unrestricted kernel polling CPU.
4. Freeze selected configurations per target/budget/thread-count on tuning. Run 1,024-query confirmation with the parent's randomized/interleaved repetitions and other baseline families. Use timing-core runs for throughput and wrapper latency; use identical configuration instrumented runs for requested bytes, observed completions, full outputs and genuine discovery-parent chains. Trace-induced output differences, if any, must be reported rather than hidden. Stage 1-thread latency/causal and 8-thread throughput independently.
5. The compiled historical dynamic-beam fork is an additional control on the page-search agent's **old-format unshuffled** graph. Its current benchmark driver still needs the matched warmup/output adapter; it must not be silently pointed at the current-format official graph. Do not list it as already measured. Native cache gaps remain explicit: the current PipeANN static path has no persistent read cache, and historical header cache members/stale usage strings do not provide a working cache control. AiSAQ/Starling/Octopus families cover other legal allocations, but their presence does not prove every cross-system composition has been implemented.

No controller/FTL proposal follows from these prepared artifacts. There is no measured B/C residual or completed strongest-baseline conclusion yet.
