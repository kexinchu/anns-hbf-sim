#!/usr/bin/env python3
"""Timing-free accounting of EXISTING SIFT1M HNSW traces; no device model.

Remote CPU invocation (paths may be remapped after input hashes are verified):
 python3 bc_trace_accounting.py --trace holdout_causal.json.gz \
   --metadata trace_metadata.json --gorder objective_long_0.npy \
   --porder porder4096_strict.npy --output fresh-output-directory

The trace freezes HNSW expansion semantics. Page-mate scoring, AiSAQ/PipeANN,
changing beam width, and actual asynchronous completion are NOT simulated.
"""
import argparse
from collections import Counter, OrderedDict
import gzip
import hashlib
import heapq
import json
from pathlib import Path
import numpy as np

PAGE_BYTES = 4096
VECTOR_BYTES = 512
EXPECTED_TRACE_SHA = 'f616163345ec29369a928dc9b42b8040cddbdac090eed1e306dc7b0622dd1d79'
EXPECTED_PORDER_SHA = 'b5bda6d52878ead1057d7ed4dd7e2aa1b7e41c4b29473ad6e712a5e38880744b'
EXPECTED_GORDER_SHA = '87ebfe7010f48b9b72284cd3fc7bd3dd7a0d35a31414e7220be6ee3e3f212d82'

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def unique(seq):
    return list(dict.fromkeys(seq))

def belady(pages, capacity):
    """Offline min-miss bound with legal receive-page staging bypass.

    A miss need not displace a more valuable retained page: the current full
    page can be consumed in the common staging slot and immediately discarded.
    """
    if capacity < 0:
        raise ValueError('Negative cache capacity')
    if capacity == 0:
        return len(pages)
    next_use = [len(pages) + 1] * len(pages)
    future = {}
    for i in range(len(pages) - 1, -1, -1):
        p = pages[i]
        next_use[i] = future.get(p, len(pages) + 1)
        future[p] = i
    resident, heap, misses = {}, [], 0
    for i, p in enumerate(pages):
        if p not in resident:
            misses += 1
            if len(resident) == capacity:
                while heap and resident.get(heap[0][1]) != -heap[0][0]:
                    heapq.heappop(heap)
                assert heap
                neg_next, victim = heap[0]
                if next_use[i] >= -neg_next:
                    # Consume via staging, bypass retained cache.
                    continue
                heapq.heappop(heap)
                del resident[victim]
        resident[p] = next_use[i]
        heapq.heappush(heap, (-next_use[i], p))
    return misses

def account(waves, predictions, capacity, grouped, lookahead, staging_pages=1):
    """Full-page reads complete immediately; sequential accounting, NOT time.

    capacity is retained-page capacity; staging_pages is separately allocated.
    staging_pages=0 reuses the eviction destination for each incoming read and
    consumes it only after completion, in this timing-free sequential ledger.
    Lookahead runs
    after current demand drainage, while still using the pre-distance queue
    snapshot. It reads at most lookahead distinct missing pages per wave.
    No later snapshot is visible. Every speculative page/eviction is charged.
    """
    cache = OrderedDict()
    stats = Counter()

    def access(page, speculative):
        if page in cache:
            item = cache.pop(page)
            if not speculative:
                stats['demand_hits'] += 1
                if item['prefetch'] and not item['used']:
                    stats['prefetch_allocations_consumed'] += 1
                item['used'] = True
            cache[page] = item
            return False
        stats['prefetch_reads' if speculative else 'demand_reads'] += 1
        if capacity:
            if len(cache) == capacity:
                _, victim = cache.popitem(last=False)
                if victim['prefetch'] and not victim['used']:
                    stats['prefetch_unused_evictions'] += 1
            cache[page] = {'prefetch': speculative, 'used': not speculative}
            stats['peak_cache_pages'] = max(stats['peak_cache_pages'], len(cache))
        return True

    for t, wave in enumerate(waves):
        demand = unique(wave) if grouped else wave
        stats['demand_accesses'] += len(demand)
        for p in demand:
            access(p, False)
        if lookahead and capacity:
            issued = 0
            # A legal snapshot carries the first eight already-scored queue
            # entries in rank order. No true future demand is consulted.
            for p in unique(p for group in predictions[t] for p in group):
                if p in cache:
                    continue
                access(p, True)
                issued += 1
                if issued == lookahead:
                    break
    stats['prefetch_unused_at_query_end'] = sum(
        x['prefetch'] and not x['used'] for x in cache.values())
    stats['total_reads'] = stats['demand_reads'] + stats['prefetch_reads']
    stats['read_bytes'] = PAGE_BYTES * stats['total_reads']
    stats['cache_budget_bytes'] = PAGE_BYTES * capacity
    stats['common_page_staging_bytes'] = PAGE_BYTES * staging_pages
    return dict(stats)

def main():
    a = argparse.ArgumentParser(description=__doc__)
    for name in ['trace', 'metadata', 'gorder', 'porder', 'output']:
        a.add_argument('--' + name, required=True, type=Path)
    a.add_argument('--cache-kib', default='0,64,256,1024,4096')
    args = a.parse_args()
    if args.output.exists():
        raise FileExistsError('Refuse to overwrite an evidence directory')
    kib_values = [int(x) for x in args.cache_kib.split(',')]
    if not kib_values or any(x < 0 or x * 1024 % PAGE_BYTES for x in kib_values):
        raise ValueError('Cache capacities must be nonnegative whole pages')
    capacities = [x * 1024 // PAGE_BYTES for x in kib_values]
    assert belady([0, 1, 0], 1) == 2, 'Staging bypass must retain A across B'
    inputs = {k: {'path': str(getattr(args, k)), 'sha256': sha(getattr(args, k)),
                   'bytes': getattr(args, k).stat().st_size}
              for k in ['trace', 'metadata', 'gorder', 'porder']}
    meta = json.loads(args.metadata.read_text())
    assert inputs['trace']['sha256'] == EXPECTED_TRACE_SHA
    assert inputs['trace']['sha256'] == meta['splits']['holdout']['sha256']
    assert inputs['porder']['sha256'] == EXPECTED_PORDER_SHA
    assert inputs['gorder']['sha256'] == EXPECTED_GORDER_SHA
    with gzip.open(args.trace, 'rt') as f:
        rows = json.load(f)
    assert len(rows) == 1024 == meta['splits']['holdout']['queries']
    assert len({r['query_id'] for r in rows}) == len(rows)
    assert sum(len(r['demands']) for r in rows) == 68193
    positions = np.load(args.porder, allow_pickle=False)
    assert positions.shape == (1000000,)
    assert np.array_equal(np.sort(positions), np.arange(1000000))
    maps = {'gorder': np.load(args.gorder, allow_pickle=False),
            'porder': positions // 8}
    geometry = {}
    for name, mapping in maps.items():
        assert mapping.shape == (1000000,)
        assert np.issubdtype(mapping.dtype, np.integer)
        assert mapping.min() == 0 and mapping.max() == 124999
        counts = np.bincount(mapping, minlength=125000)
        assert np.all(counts == 8)
        geometry[name] = {'vectors': 1000000, 'pages': 125000,
                          'records_per_page': 8, 'record_bytes': VECTOR_BYTES,
                          'page_bytes': PAGE_BYTES,
                          'meaning': 'saved vector-ID to abstract page layout; not physical HBF mapping'}
    args.output.mkdir(parents=True)
    summary, witnesses = {}, {}
    with (args.output / 'per_query.jsonl').open('w') as out:
        for name, mapping in maps.items():
            totals, checks = {}, Counter()
            for row in rows:
                qid = row['query_id']
                n = len(row['demands'])
                assert all(len(row[k]) == n for k in ['predictions', 'queue', 'parents', 'compute_counts'])
                assert len(row['answers']) == 10 and len(set(row['answers'])) == 10
                assert all(len(ranks) <= 8 for ranks in row['queue'])
                waves = [[int(mapping[i]) for i in ids] for ids in row['demands']]
                predictions = [[[int(mapping[i]) for i in group] for group in groups]
                               for groups in row['predictions']]
                seen_vectors = set()
                for ids, groups in zip(row['demands'], row['predictions']):
                    assert not seen_vectors.intersection(ids)
                    seen_vectors.update(ids)
                    assert not seen_vectors.intersection(i for g in groups for i in g)
                flat = [p for w in waves for p in w]
                grouped_flat = [p for w in waves for p in unique(w)]
                common = {'query_id': qid, 'layout': name,
                          'waves': n, 'vector_demands': len(flat),
                          'unique_demand_pages': len(set(flat)),
                          'within_wave_duplicate_page_requests': len(flat) - len(grouped_flat),
                          'repeated_pages_across_waves': len(grouped_flat) - len(set(flat))}
                # Relaxation: every earlier legal top8 prediction page is
                # assumed fetched and retained forever, at no cost. This is
                # an optimistic opportunity set, never an executable policy.
                seen_demand, seen_opportunity = set(), set()
                for t in range(n - 1):
                    seen_demand.update(waves[t])
                    seen_opportunity.update(waves[t])
                    seen_opportunity.update(p for g in predictions[t] for p in g)
                    next_pages = set(waves[t + 1])
                    absent = next_pages - seen_opportunity
                    checks['transitions'] += 1
                    checks['next_parent_outside_top8'] += row['parents'][t + 1] not in row['queue'][t]
                    checks['next_wave_pages_not_previously_demanded'] += len(next_pages - seen_demand)
                    checks['next_wave_pages_outside_all_prior_top8_opportunities'] += len(absent)
                    checks['transitions_with_outside_page'] += bool(absent)
                    if absent and t >= 2 and name not in witnesses:
                        witnesses[name] = {
                            'selection': 'first trace-order query and transition t>=2 meeting condition',
                            'query_id': qid, 'wave': t, 'next_parent': row['parents'][t + 1],
                            'next_parent_in_top8': row['parents'][t + 1] in row['queue'][t],
                            'absent_next_pages': sorted(absent),
                            'all_prior_demand_pages': sorted(seen_demand),
                            'all_prior_top8_opportunity_pages': sorted(seen_opportunity),
                            'complete_query_record': row,
                            'scope': 'information-release witness against frozen top8 opportunity set; NOT a winning policy or strongest-baseline counterexample'}
                for cap in capacities:
                    lower = belady(grouped_flat, cap)
                    lower_total = belady(grouped_flat, cap + 1)
                    # First four retain a dedicated scratch/receive page. The
                    # last three use every budgeted page as retained storage,
                    # receiving directly into a replacement slot. No extra
                    # page is allocated; no slot is read while being filled.
                    policies = [('raw_lru', False, 0, False),
                                ('grouped_lru', True, 0, False),
                                ('grouped_top8_eager64', True, 64, False),
                                ('grouped_top8_eager128', True, 128, False),
                                ('grouped_lru_total_slots', True, 0, True),
                                ('grouped_top8_eager64_total_slots', True, 64, True),
                                ('grouped_top8_eager128_total_slots', True, 128, True)]
                    for policy, grouped, lookahead, total_slots in policies:
                        effective_capacity = cap + int(total_slots)
                        stats = account(waves, predictions, effective_capacity,
                                        grouped, lookahead, staging_pages=0 if total_slots else 1)
                        assert stats['cache_budget_bytes'] + stats['common_page_staging_bytes'] == (cap + 1) * PAGE_BYTES
                        if policy == 'grouped_lru':
                            assert lower <= stats['demand_reads']
                        if policy == 'grouped_lru_total_slots':
                            assert lower_total <= stats['demand_reads']
                        record = dict(common, policy=policy, nominal_cache_pages=cap,
                                      total_physical_pages=cap + 1,
                                      belady_retained_contract_misses=lower,
                                      belady_total_budget_optimistic_misses=lower_total, **stats)
                        out.write(json.dumps(record, separators=(',', ':')) + '\n')
                        key = f'{policy}/cache_pages={cap}'
                        total = totals.setdefault(key, Counter())
                        total.update({k: v for k, v in stats.items()
                                      if k not in ['peak_cache_pages', 'cache_budget_bytes', 'common_page_staging_bytes']})
                        total['queries'] += 1
                        total['unique_demand_pages'] += common['unique_demand_pages']
                        total['belady_retained_contract_misses'] += lower
                        total['belady_total_budget_optimistic_misses'] += lower_total
            summary[name] = {'aggregate_counts': {k: dict(v) for k, v in totals.items()},
                             'opportunity_relaxation': dict(checks)}
    document = {
        'schema': 'bc-timing-free-accounting-v1', 'inputs': inputs,
        'script_sha256': sha(Path(__file__)), 'geometry': geometry,
        'queries': len(rows), 'cache_pages': capacities,
        'answers': 'archived unchanged answer IDs; native agreement is existing metadata, not rerun here',
        'native_search_executed': False, 'device_timing_model_executed': False,
        'latency_qps_claim_permitted': False,
        'budget': 'Each nominal capacity C has total physical budget C+1 pages. Dedicated-stage controls retain C; total_slots controls retain C+1 and receive directly into replacement slots. Existing graph/queue/control storage is common and not free.',
        'causality': 'each query cold and separate; waves consumed in saved order; top8 uses snapshot at current wave only',
        'limits': ['No time, in-flight state, bandwidth, sensing, physical bank mapping or GPU execution',
                   'Eager lookahead is one accounting order, not the historical asynchronous outstanding-window policy',
                   'OPT(C) with staging bypass bounds only the C-retained-page contract, not overall C+1-page budget',
                   'OPT(C+1) is an optimistic overall-page-budget bound for fixed grouped demand order; implementation may require replacing/receiving into one of those slots',
                   'Full-page mate scoring and altered graph traversal require new closed-loop quality validation',
                   'SIFT1M is resident-feasible and is not an out-of-HBM deployment'],
        'summary': summary}
    (args.output / 'accounting.json').write_text(json.dumps(document, indent=2))
    (args.output / 'witnesses.json').write_text(json.dumps(witnesses, indent=2))
    print(json.dumps({'complete': True, 'output': str(args.output),
                      'counts': summary, 'no_timing_model': True}, indent=2))

if __name__ == '__main__':
    main()
