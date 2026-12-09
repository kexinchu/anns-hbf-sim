# Reproducing the native host ablations

All measured search batches ran on `kec23008@cloudsys01.engr.uconn.edu`.
Set `R=/home/kec23008/bc-native-closedloop-20261123` and
`O=$R/host-ablation-v1`. Existing read-only indexes remain under
`/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123`.
Builds and FP64 checking ran on cloudsys02; no cloudsys02 timing enters results.
The original data, baseline source/versions and resource conventions are in the
[previous reproduction record](../bc-native-closedloop-2026-11-23/REPRODUCE.md).
The [execution contract](CONTRACT.md) is the measurement specification.

**Frozen artifacts.** `host-final-evidence.tar.gz` contains 4,628 raw files plus
`evidence-manifest.json`; its SHA256 is
`1270c1b319e826880a10a6ff44e308871bcff057ca68efd90d687a222cc908dc`.
It is already expanded locally as `evidence/`. Every file was checked against
the archived size/hash manifest. Source is `host-source-v3.tar.gz`, SHA256
`6da6bbef69de998c0ffc1d0c3e080d7a983cb3de57342ef019f53747784bda9e`.
Build metadata for all three versions is `host-build-metadata.tar.gz`, SHA256
`de3f9e666f3401b3bb09ec920099e983da159b76a9ec6f9d88619c9f53a88fb6`.
Large original vectors/indexes, duplicate training split vectors and deployed
binaries are retained remotely rather than duplicated in the evidence tar.

**Execution.** Do not rerun the coordinators against the frozen destinations.
Each case runner and matrix runner refuses an existing output directory. A new
replication can use the saved matrices and unique output directories, serially:

```sh
R=/home/kec23008/bc-native-closedloop-20261123
O="$R/host-ablation-v1"
python3 "$O/run_campaign.py" --matrix "$O/confirmation/matrix.json" --out "$O/replication-main-UNIQUE"
python3 "$O/run_campaign.py" --matrix "$O/fill-confirmation/matrix.json" --out "$O/replication-fill-UNIQUE"
python3 "$O/run_campaign.py" --matrix "$O/aisaq-repair/matrix.json" --out "$O/replication-aisaq-UNIQUE"
```

The first matrix deliberately preserves its five invalid AiSAQ commands; leave
them in the historic artifact. For a corrected new main replication, create a
new matrix, add `--cpus 32-39` to those commands, and document the change. The
separate `aisaq-repair/matrix.json` already has the valid command and simultaneous
host controls. Never replace missing historic numbers with another epoch.
Every invocation acquires the shared `measurement.lock`. The wrappers are at
`$R/run_pipe_host_v2.py`, `$R/run_pipe_host_v3.py`, `$R/run_page_joint.py`; the
coordinators and matrices are under `$O`. `run_campaign.py` preserves failed
cases and continues: a completed matrix is not by itself a validity certificate.

For the exact measured protocol, replay the five tuning/refinement matrices in
`page-tune`, `pipe-tune-v2`, `pipe-refine`, `pipe-concurrency`, `fill-tune` into fresh
directories first. The executed selections are `selection.json` and
`fill-selection.json`. Their inherited metadata caveat is documented in
`selection-annotation.json`; actual results always come from the case summaries.
The scripts `finish_campaign_v3.py` and `run_fill_campaign.py` document selection
and block construction; do not overwrite their old outputs.

**Implementation identities.** Original guarded Pipe source was copied into
isolated `pipe-src`, then `pipe-src-v2`, then `pipe-src-v3` on cloudsys02. Apply
`patch_pipe.py`, `patch_pipe_ooo.py`, `patch_fill.py` in that order only to the
corresponding new copy, never to an upstream worktree in place. The complete
v3 archive is already patched. v1 adds immutable training-ranked pages and
host timestamps; v2 adds any-completed retirement with explicit page ownership;
v3 adds filling the current adaptive I/O window. Completion policy0 is FIFO,
policy1 is early publication but FIFO retirement (preflight only), policy2 is
any-completed retirement. v3 `--fill-window 0` disables only the fill change.
These are CPU read-only search changes. They require successful full4KiB reads.

The retained CMake build directories use GCC11, io_uring, tcmalloc, OpenBLAS,
OpenMP, `-O3 -march=native`, `READ_ONLY_TESTS` and `NO_MAPPING`, with static
libpipeann and native AVX512/VPOPCNTDQ. Read the archived `flags.make`, `link.txt`
and `CMakeCache.txt` for exact compilation; do not assume portable CPU flags.
Existing builds can be rebuilt on cloudsys02 with:

```sh
cmake --build /home/kec23008/bc-native-closedloop-20261123/host-ablation-v1/pipe-src-v3/build-static --target search_disk_index -j8
```

A rebuilt binary must get a new identity and new runs; the measured deployment
hashes are preserved in every case and `final-runtime-snapshot.json`:

| Binary | SHA256 |
|---|---|
| pipe-host | cc007b94a3ddeb9862d271bacee007c15de80cf8d4a97b841474769313e9ec49 |
| pipe-host-v2 | 5feb5ef7c75a950f7b0c012f68a09019ea494fa8062e9a8e09d6d886bf724d76 |
| pipe-host-v3 | bbc30bd87e844b3fe66c965d8408a9dfc53d6b8e95ee0a331fe78a47c8cfbde0 |

Cache ranks are `pipe-nav10-rank.bin` and `pipe-nav50-rank-budget.bin`.
`train_pipe.py`, `train_nav50_bounded.py` and the training records explain the
99,899-query independent base-sample training. The old unbounded nav50 training
exceeded the cap and is not an admissible construction. No-cache controls retain
the same total memory ceiling, not an artificially reduced budget. Query workers
16/32 still share exactly the CPU32–39 mask.

**Analysis without re-running searches.** The statistics scripts refuse an
existing destination. Run against the expanded evidence with a new path:

```sh
python3 summarize_campaign.py --root evidence --out /tmp/host-main-NEW
python3 summarize_extra.py --phase evidence/fill-confirmation --out /tmp/host-fill-NEW.json
python3 summarize_extra.py --phase evidence/aisaq-repair --out /tmp/host-aisaq-NEW.json
python3 analyze_timeline.py --case evidence/profiles/r1-cfg-106513af8a1a --output /tmp/host-timeline-NEW.json
python3 profile_breakdown.py --root evidence --out /tmp/host-breakdown-NEW.json
```

FP64 audit, using the original full vectors on cloudsys02 and a new output path:

```sh
/home/kec23008/miniconda3/envs/gpu-anns/bin/python audit_outputs.py \
  --data /home/kec23008/bc-native-closedloop-20261123/data \
  --cases /home/kec23008/bc-native-closedloop-20261123/host-ablation-v1/host-final-evidence \
  --out /tmp/host-fp64-NEW.json
```

`final-fp64-audit.json` contains all418 effective cases, including tuning,
preflights, anchors and profiles. `verify_evidence.py` reconciles these against
every summary, checks selected quality/resources, and validates profile parent
ordering and byte accounting. Its frozen result is `FINAL_AUDIT.json`; rerun in
a copied analysis directory with a fresh audit destination.

**Trace schema and interpretation.** In each `native.L*.jsonl`, `host_reads`
contains `[node, offset, length, selected_ns, call_begin_ns, call_end_ns,
cqe_observed_or_copy_complete_ns, publication_ns, cache_hit]`.
`host_events` contains `[ns, kind, id, a, b, c, d]`: kind0 search start; kind1
first discovery with parent in `a`; kind4 consumption; kind5/6 neighbor scoring
begin/end; kind7 changed eligibility snapshot `(id=window, a=unread_flags,
b=host_not_finished, c=request_deque_size, d=staged_pages)`; kind8 termination;
kind9 drain completion. No kind represents hardware bank idle or NAND sense.
`native.L*.meta.json` provides `batch_origin_ns`; wrapper `begin_us/end_us`
are relative batch offsets. They describe scheduling in a closed batch,
not an online arrival process. Profile query row IDs map through the original
data manifest/profile_qids. The complete source/profiles preserve the native
events as well as these host events.

No hidden physical state is inferred. First discovery does not assert all
dependencies are satisfied; flags can include cache hits; CQE is first observed
by userspace, not the device-completion instant. Overlapping spans are not
additive wall time. Short prewarmed search batches do not establish long-run
SSD stationarity. HBF hardware measurements and GPU execution are absent.
