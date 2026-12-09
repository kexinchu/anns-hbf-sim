# Native B/C comparison: reproduction and evidence boundaries

The authorized measurement host is `cloudsys01.engr.uconn.edu`, account `kec23008`.
Experiment root is `/home/kec23008/bc-native-closedloop-20261123`.
The isolated NVMe directory is `/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123`.
Source builds and original full vectors are retained on cloudsys02; its HDD timings are excluded.

## Frozen sequence

Every command refuses to overwrite an existing result directory. Reproduction needs new
output names and a corresponding selection manifest; do not rerun these commands against
the original artifacts. Do not run another NVMe experiment concurrently. All native commands
and provenance are in each case's `config.json`, `configuration.json`, or `case.json`,
`run.json`, and the enclosing matrix manifest.

```sh
python3 run_matrix_v2.py --root /home/kec23008/bc-native-closedloop-20261123 \
  --matrix revalidation_v1.json --output tuning-revalidation-v1
python3 freeze_selection.py --root /home/kec23008/bc-native-closedloop-20261123 \
  --revalidation tuning-revalidation-v1 --output-prefix final-v1
python3 run_matrix_v2.py --root /home/kec23008/bc-native-closedloop-20261123 \
  --matrix final-v1-test.json --output final-v1-test
python3 run_matrix_v2.py --root /home/kec23008/bc-native-closedloop-20261123 \
  --matrix final-v1-counters.json --output final-v1-counters
python3 run_matrix_v2.py --root /home/kec23008/bc-native-closedloop-20261123 \
  --matrix final-v1-profiles.json --output final-v1-profiles
```

The runtime fingerprints bind actual input splits, index files and symlink destinations,
cache rankings, adapters, binaries, and private libraries. Full SHA256 is checked once per
matrix; identities and small-file contents are checked before/after each native run.
This is cooperative reproducibility protection, not protection against a hostile filesystem race.

## What is being compared

Four native families: AiSAQ, Starling, Octopus C5, and current PipeANN. The graph/layouts
may differ across families. Each competes at recall floors .95/.99, one/eight workers,
and observed whole-process serving peak RSS caps 256/512 MiB. All workers use CPU32–39.
Memory is observed with GNU time and sampled RSS/PSS, not enforced with cgroups.
The index is loaded before the measured search batch, followed by 512 independent warmup
queries; preparation and file export do not count in native search throughput. This is a
closed-loop loaded-index query comparison, not an online arrival/SLO experiment.

Tuning uses 256 queries; confirmation uses the previously exposed 1,024-query research
cohort; profiles use its first32 queries. Exact full-corpus truth and distance ties are
fixed. Cache selection uses separate training inputs. Page cache rankings are preconstructed,
with construction memory/time recorded separately. AiSAQ sample/hybrid selection still
runs during process initialization: it is excluded from query QPS but included in peak RSS,
and its resulting cache-ID hash is retained per run. Test queries never choose parameters.

`revalidation_v1.json` retains 146 branch representatives across the four families,
with three newly shuffled tuning blocks and six immutable anchors. Only these new timings
rank finalists. The selected manifest is written before any final test runs. Five shuffled
confirmation blocks retain all outcomes, including failed quality/resource points and
nonstationary anchors. The detailed threshold is in `SELECTION_PROTOCOL.md`.

## Compatible implementation controls and limitations

- AiSAQ includes resident PQ when it fits, full/auto inline layouts, and stronger legal
  cache choices. A local explicit uncapped/hybrid node cache removes the upstream 100k
  BFS limit. Unsupported compact external-PQ EOF-tail behavior is excluded, not repaired
  by silently changing data. Source/completion audits are under `aisaq/`.
- Page families include memory navigation, page layout/search, and dynamic width where
  supported, plus frozen node caches and an ordinary local immutable whole-page cache.
  Whole-page caching is labeled as a local compatible extension, not the published default.
  Native duplicate-ID and cache-training cursor bugs were fixed before selection. Invalid
  older runs are retained but cannot compete. Source/provenance are under `pagesearch/`.
- PipeANN compares beam/pipe, PQ/RaBitQ representations, navigator allocations and polling
  controls. The frozen guarded read-only binary validates every CQE length. Its current
  version is distinguished from the original OSDI artifact. Provenance is under `pipeann/`.

No single implementation combines every feature from every paper. Unsupported cross-family
combinations, broader IVF scans, data scale, update workloads and physical placement remain
explicit limits; a winner among this set is not a globally optimal ANNS algorithm.

## Read and dependency interpretation

Pipe timing bytes are audited `native_ios * 4096` for the exact fixed SIFT layout and binary,
including issued but unexpanded prefetches. Page timing has actual submitted/completed bytes,
separate from logical hits. Generic AiSAQ request lengths can include 512-byte PQ sectors, so its I/O count
cannot generally be multiplied by4096. The actually selected full128/R64/inline64
paths were separately source/loader/guard audited: all query reads are4KiB graph reads,
and every selected counter/profile confirms zero external PQ I/O. Thus those exact
selected timing runs also have directly certified `n_ios * 4096` bytes. Separate
counter arms retain output/quality differences and overhead; their counts are not
silently substituted into timing runs.

AiSAQ graph/PQ barriers, page logical/miss waves, and Pipe discovery-parent chains/inflight
events have different semantics. A discovery chain is not the full ranking dependency DAG.
Submit-to-host-observed completion includes queues and scheduling; it does not isolate
NVMe service time. No metric here measures NAND senses, physical bank imbalance, HBF,
or GPU execution. The uncalibrated HBF simulator is not used.

## Decision

The final offline checks must establish result correctness, actual recall, resource
eligibility, paired timing uncertainty, anchor stability, and diagnostic/timing identity
before reporting a comparison. Improvements among existing methods can refute a weak
baseline argument; they do not establish room for a new controller. Failure to establish
such room stops the scoped controller proposal, while unmeasured B/C questions remain open.
