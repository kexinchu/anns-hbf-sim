#!/usr/bin/env python3
"""Read-only numerical summary; execute on remote CPU beside accounting.json."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
data = json.loads((root / 'accounting.json').read_text())
witness = json.loads((root / 'witnesses.json').read_text())
out = {'no_timing_model': True, 'source_sha256': data['script_sha256'], 'layouts': {}}
for layout, result in data['summary'].items():
    rows = []
    for cap in data['cache_pages']:
        record = {'nominal_cache_pages': cap, 'total_physical_bytes': (cap + 1) * 4096}
        for policy in ['raw_lru', 'grouped_lru', 'grouped_lru_total_slots',
                       'grouped_top8_eager64_total_slots',
                       'grouped_top8_eager128_total_slots']:
            r = result['aggregate_counts'][f'{policy}/cache_pages={cap}']
            n = r['queries']
            record[policy] = {'reads_per_query': r['total_reads'] / n,
                              'total_bytes': r['read_bytes'],
                              'demand_reads_per_query': r.get('demand_reads', 0) / n,
                              'prefetch_reads_per_query': r.get('prefetch_reads', 0) / n}
        r = result['aggregate_counts'][f'grouped_lru_total_slots/cache_pages={cap}']
        record['compulsory_pages_per_query'] = r['unique_demand_pages'] / r['queries']
        record['opt_retained_contract_pages_per_query'] = r['belady_retained_contract_misses'] / r['queries']
        record['opt_total_budget_pages_per_query'] = r['belady_total_budget_optimistic_misses'] / r['queries']
        record['ordinary_minus_opt_total_pages_per_query'] = (r['total_reads'] - r['belady_total_budget_optimistic_misses']) / r['queries']
        rows.append(record)
    w = witness[layout]
    out['layouts'][layout] = {'cache_sweep': rows,
        'opportunity_relaxation': result['opportunity_relaxation'],
        'first_witness': {k: w[k] for k in ['query_id', 'wave', 'next_parent', 'next_parent_in_top8', 'absent_next_pages']},
        'witness_answers': w['complete_query_record']['answers']}
(root / 'compact_summary.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
