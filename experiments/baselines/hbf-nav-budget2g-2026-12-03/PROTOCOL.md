# Expanded graph navigation under a 2 GiB device budget

Status: asset and capacity audit; no new performance result yet. Earlier 10M/4GiB artifacts remain unchanged.

## Frozen requirements

- All numerical preparation, index building, ground truth, GPU experiments and model replay execute only on authorized remote servers. GPU timing uses an idle A6000 with a foreign-process guard.
- Algorithm-serving GPU budget: 2 GiB, including compressed codes, graph/navigation, mappings, cache metadata, workspaces and staging. Context is reported separately. Offline build memory is separate and explicitly disclosed. CPU backing and pinned staging are separately bounded.
- Preserve strict recall@10 >= 0.96 and the existing query split where the same dataset family is available: training 0:4096, calibration 4096:4608, final 4608:8704. Recompute full-corpus ground truth after enlargement; old 10M answers are invalid for the enlarged corpus.
- Keep the same 128-query ready window initially. Freeze parameters on calibration, then evaluate all 4096 independent queries with three timing repetitions. Preserve failed configurations and every test result; no test-based tuning.
- Official CAGRA output may contain the documented UINT32_MAX/FLT_MAX tail. Refine all valid returned candidates up to the requested K, masking tail entries without reading invalid vector IDs; require at least10 distinct valid candidates. Record actual per-query candidate counts. This replaces the initial overly strict exact-R cardinality check, not the recall gate. The installed official MULTI_CTA final selector was experimentally found to reject K>1024; larger aggregate candidate sets require explicitly costed multiple searches/union, rather than silently assuming support.

## Establish the capacity boundary

Use real additional vectors, not duplicated or perturbed copies of the 10M corpus. Select the enlarged corpus after checking available data and storage. An old large cuVS index failing the budget is insufficient: inspect supported graph degree, code size/precision, workspace and quality-feasible resident configurations. State exactly which representation family is excluded by capacity and which alternatives remain untested; do not claim a universal impossibility proof.

Retain official cuVS as a strong control even when an entire index cannot be loaded: examine supported host-backed, sharded, sequentially streamed and compressed search paths. Count shard/index transfers, candidate merges, selection and exact refinement against the same serving budget and quality. Do not exclude a feasible resident or sharded control to manufacture an external-navigation bottleneck.

## Allocation question

Compare code-heavy, navigation-heavy and ordinary page-cache-heavy allocations, along with their strongest compatible combination. Compressed codes and graph metadata have joint minimum requirements; reducing one component may introduce external reads or decoding/compute. Charge those costs, along with cache maps and prefetch buffers. Within-index allocation ablations and different-index system controls are separate comparisons.

Predictions to distinguish: resident codes avoid scattered candidate-score reads; resident adjacency reveals future addresses without dependent graph reads; page caches exploit actual reuse without permanent structural residency. A static allocation that wins only on training paths does not establish a generalizable policy.

## Measurement contract

Report data-ready GPU compute, transfer/service waiting, host control, and full CPU-memory/PCIe endpoint separately. Preserve legal cuVS stream synchronization and documented missing-result sentinels from the prior validated control. Do not sum overlapping CUDA event spans into GPU active time or infer wait time by subtracting unrelated passes.

HBF uses an explicit 3 TB/s link model. Page mapping, bank count, sense latency, buffer state, queueing and dependency assumptions must be declared. Physical page counts and frozen-order sense diagnostics are distinct from an overlap-aware latency model. Only a validated causal timeline can support modeled HBF endpoint latency; otherwise report bounds and the missing evidence.

## Storage safeguards

The first live inventory found cloudsys02 root/home with only about 473 MiB free and /dev/shm with about 262 GiB free. These values are not reservations and must be rechecked before writes. Never delete previous results or user datasets. Large temporary artifacts require an explicitly adequate destination; volatile tmpfs artifacts must be labeled and their source/provenance retained.
