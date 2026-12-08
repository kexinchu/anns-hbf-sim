#!/usr/bin/env python3
"""Timing-free fixed-trace bounds with the actual initial static cache.

No benchmark, simulated device timing, or change to source results. When the
entire reference working set fits the page-slot budget, the minimum fetch count
with initial contents S0 is exactly |U-S0|: each such page must be fetched and
an omniscient retention/coalescing policy can fetch it once. Scheduling may
delay consumers; this is a bytes oracle, not a throughput oracle.
"""
import csv, hashlib, json, statistics, struct
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / 'bc-native-closedloop-2026-11-23'
RAW = BASE / 'evidence/final-native-results-v1'
OUT = Path(__file__).resolve().parent / 'accounting.json'
assert not OUT.exists()
selection = json.loads((RAW / 'final-v1-selection.json').read_text())
cells = json.loads((BASE / 'final-analysis-v1/all_cells.json').read_text())
results = []
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for cell in cells:
    if cell['threads'] != 8 or cell['budget_mib'] != 512 or cell['family'] not in ['starling', 'octopus']:
        continue
    key = cell['selected_key']
    d = RAW / 'final-v1-profiles' / ('profile-' + key)
    config = json.loads((d / 'case.json').read_text())
    summary = json.loads((d / 'summary.json').read_text())
    ncache = config['page_cache_pages']
    artifact_dir = Path(config['page_cache_artifact']).parent.name
    rank = RAW / 'pagesearch/page-cache-artifacts' / artifact_dir / 'page_offsets.bin'
    assert sha(rank) == summary['page_cache_artifact']['page_offsets_sha256']
    raw = rank.read_bytes()
    magic, n = struct.unpack('<II', raw[:8])
    assert magic == 0x31504342 and len(raw) == 8 + n * 8
    initial = set(struct.unpack('<' + 'Q' * n, raw[8:])[:ncache])
    assert len(initial) == ncache
    trace = d / f"timeline_L{config['L']}.csv"
    events = list(csv.DictReader(trace.open()))
    refs = [int(e['read_offset']) for e in events]
    assert all(int(e['read_bytes']) == 4096 for e in events)
    assert {int(e['query_local_id']) for e in events} == set(range(32))
    unique = set(refs)
    misses = sum(p not in initial for p in refs)
    assert misses * 4096 == summary['physical_requested_bytes_mean'] * 32
    assert len(refs) * 4096 == summary['logical_requested_bytes_mean'] * 32
    assert len(unique) <= ncache
    optimum = len(unique - initial)
    assert optimum <= misses
    full = json.loads((RAW / 'final-v1-test' / ('test-b1-' + key) / 'summary.json').read_text())
    total_refs = round(full['logical_requested_bytes_mean'] * 1024 / 4096)
    assert total_refs * 4096 == full['logical_requested_bytes_mean'] * 1024
    results.append(dict(family=cell['family'], target=cell['target'], selected_key=key,
        profile_queries=32, cache_pages=ncache, profile_logical_references=len(refs),
        profile_unique_pages=len(unique), profile_initial_hits_unique=len(unique & initial),
        profile_baseline_fetches=misses, profile_min_fetches_fixed_initial=optimum,
        profile_fetch_reduction_fraction=1-optimum/misses,
        profile_oracle_bytes_per_query=optimum*4096/32,
        profile_baseline_bytes_per_query=misses*4096/32,
        profile_byte_efficiency=optimum/misses,
        full1024_total_logical_references=total_refs,
        full1024_union_fits_cache_proven_from_reference_count=total_refs <= ncache,
        full1024_current_bytes_per_query=cell['host_read_bytes_per_query_median'],
        full1024_qps_median=cell['qps_median'],
        full1024_delivered_host_bytes_per_second=cell['qps_median']*cell['host_read_bytes_per_query_median'],
        profile_source_sha256=sha(trace), rank_sha256=sha(rank)))
OUT.write_text(json.dumps(dict(
    scope='Exact miss-count optimum only for each fixed 32-query logical trace, same initial trained cache, 60000 page slots, future-aware retention/coalescing, no extra reads, no latency constraint. Does not preserve timed releases or async issue order. Future metadata/control costs relaxed; this is not an implemented policy or QPS bound. The 1024-query result is only a union-size bound, not a full address-trace analysis.',
    input_selection_sha256=sha(RAW/'final-v1-selection.json'), script_sha256=sha(Path(__file__)), rows=results), indent=2)+'\n')
print(json.dumps(results, indent=2))
