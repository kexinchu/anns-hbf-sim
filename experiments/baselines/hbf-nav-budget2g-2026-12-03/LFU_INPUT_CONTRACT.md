# CPU LFU baseline implementation contract

`train_joint_lfu.py` is implemented and its remote CPU toy checks passed. No formal rankings exist yet: real complete navigation traces, terminal candidates and a measured shared allocation contract are still required. No GPU imports or local numeric execution occur.

Navigation manifest:

```
complete: true
runtime_gate_passed: true
trace_passes_per_query: 1
overflow: 0
query_rows: [0,4096]
event_schema: le_u32_query_cta_round_type_node_reserved_24bytes
event_count: exact total across files
identity: {dataset_manifest_sha256, query_sha256, graph_sha256,
           pq_artifact_manifest_sha256, ...}
parameters: {K, L, width, R, ...}
representations:
  graph/code: {rows:32000000, row_stride_bytes, logical_bytes,
               grain_bytes:2097152, layout:row_major_fixed_stride}
files: [{path, sha256, event_count, payload_offset_bytes, query_offset}, ...]
```

Each event is six little-endian uint32 fields: query, CTA, round, type, node, reserved. Types1/2 mean expanded graph-parent/PQ-scored code node. Duplicates remain. Code initialization events in round0 count; graph-parent events require round>=1. `query_offset` converts stored query IDs to original source rows; all4096 must appear and no row outside training is accepted. Reserved must be zero. Binary file byte lengths and hashes are checked.

Terminal manifest has the same `identity`, `parameters`, complete flag and query range; files entries are `{path,sha256,query_offset,query_count}` and NPZ `ids` has uint32 shape[query_count,R]. Each query occurs exactly once; all4096 are covered. Per-query duplicate IDs or out-of-range IDs are rejected. Raw LFU counts candidate occurrences; it does not infer graph demand from terminal IDs.

Allocation contract contains the same identity/parameters and:

```
shared_fixed_ledger_verified: true
device_limit_bytes: 2147483648
host_pinned_limit_bytes: 17179869184
host_pinned_peak_bytes: measured upper bound across compared arms
nonplacement_peak_bytes: measured common nonplacement reserve
placement_capacity_bytes: identical capacity for EVERY arm, divisible4096
proof_path, proof_sha256: measured allocation-proof artifact
quotas_bytes:
  code_heavy/nav_heavy/raw_heavy/balanced/[optional named arms]:
    {code: bytes, graph: bytes, raw: bytes}
```

Every quota sum must exactly equal placement_capacity; graph/code bytes must be divisible2MiB, raw by4KiB. Fixed measured reserve plus placements must fit2GiB. The planned support quotas total1536MiB, but this is not an allocation proof and is not pre-approved by this tool. The proof hash must match an existing artifact. The producer is responsible for measuring the common reserve, including book/workspace/staging/selection/any device mapping state for all arms.

Each graph/code node counts every chunk touched by its full fixed-stride row; rows straddling a2MiB boundary increment both. This requires a verified row-major descriptor. If the actual code matrix is interleaved, variable-length, offset or padded differently, do not relabel it row-major to pass: export a correct address translator before running. Matrix file headers are excluded from the device logical array.

Outputs contain full deterministic per-type frequency rankings and sorted selected chunk IDs for every quota, plus `joint_ordinary_greedy`. Joint selection uses request-hit occurrences per byte, with exact integer density (raw frequency×512 versus graph/code frequency). Ties prefer code, then graph, then raw, then ascending ID; items that do not fit are skipped. Zero-score filling retains the same capacity. This greedy algorithm is neither optimal knapsack nor oracle. It is the ordinary LFU fairness baseline, not novelty.

The3types are compatible components, not mutually exclusive algorithms. All trained selections use the same navigation trace and terminal search contract. Output total bytes are exactly equal, but frequency benefit is not sense benefit or miss-wave benefit. Raw page feed and deduplicated vector feed use the same learned page selection but incur different transfer volume; benchmark both explicitly. A full-page demand proxy is not a measured GPU cacheline request trace or an HBF latency prediction.

Remote invocation, only after producers publish complete manifests:

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /dev/shm/hbf-nav-budget2g-kec23008-20261203/cuvs2610/bin/python \
  /home/kec23008/hbf-nav-budget2g-2026-12-03/train_joint_lfu.py \
  --nav-manifest NAV.json --terminal-manifest TERMINAL.json \
  --allocation-contract LEDGER.json --out FRESH_OUTPUT_DIRECTORY
```

## Required access and physical reserve fields (review update)

Each graph/code representation must provide `row_access_bytes` and `access_contract_verified: true`, in addition to `row_stride_bytes`. Stride addresses rows; accessed bytes determine touched chunks. Fixed degree32 graph reads128B; VPQ reads4B VQ header plus4-byte-rounded PQ bytes, excluding unread stride padding.

Allocation contract must include `device_ledger_limit_bytes` and `physical_reserve_bytes`. Their sum must not exceed2GiB; placement plus measured nonplacement peak must fit the ledger. Current intended split is1984MiB ledger+64MiB reserve, subject to measured proof. Host16GiB remains pinned allocation cap, not total CPU backing RAM.

## Same-call terminal and legal padding

Terminal files may be NPY arrays or NPZ `ids` arrays. Each file provides query_offset, query_count and exact valid_counts. Top-level invalid_id must equal4294967295. Arrays must be uint32; IDs belowN are genuine candidates, UINTMAX alone is ignored as the explicitly validated official padding, all other out-of-range IDs are rejected. Each query must retain at least10 distinct valid IDs; R is the output-slot bound, not a requirement to fabricate1024 candidates. Navigation and terminal hashes/parameters/identity must match the same capture call.

## Evaluation split separation

The LFU trainer always accepts only original training queries0:4096. The demand tool accepts an explicit training/calibration/test split and matching manifest range; held-out test is4608:8704. A declared subset needs its predeclared manifest hash. Every evaluated placement declares its training rows0:4096. Training statistics are not evidence of generalized sense savings.
