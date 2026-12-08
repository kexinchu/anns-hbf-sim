"""Audit archived serial timing identities; no new performance simulation."""
from pathlib import Path
import copy
import hashlib
import json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'hbf-abc-experiment-design-2026-11-24/execution/shared/native-formal-v1/P3-quality4096'

def check(rows, summary, config):
    assert config['index_resident'] is True
    assert config['raw_cache'] == 'none'
    assert config['model']['performance_ready'] is False
    assert config['model']['hardware_calibrated'] is False
    previous = 0
    next_query = config['args']['start']
    read_ps = compute_ps = delivery = 0
    fractions = []
    for row in rows:
        assert row['rep'] == summary['rep'] == 0
        assert row['query_begin'] == next_query
        assert row['query_count'] == config['args']['batch']
        next_query += row['query_count']
        known, visible, end = (row[k] for k in ('address_known_ps', 'read_completed_ps', 'completed_ps'))
        search = round(row['search_gpu_ms'] * 1e9)
        refine = round(row['refine_gpu_ms'] * 1e9)
        assert search >= 0 and refine >= 0
        assert known == previous + search
        assert known <= visible <= end
        assert end == visible + refine
        assert row['gpu_peak_allocated_bytes'] + row['pool_reserved_bytes'] <= config['budget_bytes']
        fractions.append((visible-known)/(end-previous))
        read_ps += visible-known
        compute_ps += search+refine
        delivery += row['read_counters']['delivery_bytes']
        previous = end
    assert next_query - config['args']['start'] == summary['queries'] == config['args']['count']
    assert previous == summary['model']['now_ps'] == read_ps+compute_ps
    assert abs(previous-summary['modeled_seconds']*1e12) <= 1
    assert delivery == summary['model']['counters']['delivery_bytes']
    assert abs(compute_ps/1e9-sum(summary['gpu_measured'][k] for k in ('search_ms','refine_ms'))) < len(rows)*1e-9
    return dict(windows=len(rows), queries=summary['queries'], compute_ms=compute_ps/1e9,
                conditional_read_ms=read_ps/1e9, conditional_total_ms=previous/1e9,
                read_fraction=read_ps/previous, maximum_window_read_fraction=max(fractions),
                zero_read_fixed_other_cost_speedup=previous/compute_ps,
                delivery_bytes=delivery)

if __name__ == '__main__':
    rows = [json.loads(line) for line in (SOURCE/'timeline.jsonl').read_text().splitlines()]
    summary = json.loads((SOURCE/'summary.json').read_text())[0]
    config = json.loads((SOURCE/'config.json').read_text())
    assert hashlib.sha256((SOURCE/'source.py').read_bytes()).hexdigest() == config['source_sha256']
    result = check(rows, summary, config)
    rejected = []
    for name in ('early_visibility','missing_window','free_compute','wrong_delivery'):
        bad = copy.deepcopy(rows)
        if name == 'early_visibility': bad[0]['read_completed_ps'] = bad[0]['address_known_ps']-1
        elif name == 'missing_window': bad.pop(1)
        elif name == 'free_compute': bad[0]['search_gpu_ms'] = 0
        else: bad[0]['read_counters']['delivery_bytes'] += 64
        try: check(bad, summary, config)
        except AssertionError: rejected.append(name)
        else: raise RuntimeError('audit accepted mutation: '+name)
    result.update(status='PASS', scope='ARCHIVED_SERIAL_CONDITIONAL_IDENTITY_ONLY',
                  performance_ready=False, hardware_calibrated=False,
                  new_gpu_or_hbf_experiment=False, mutations_rejected=rejected,
                  baseline_fully_optimized=False,
                  conclusion='No >=10% latency reduction by eliminating read time alone in this frozen configuration; general hypothesis unresolved.',
                  source_hashes={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()
                                 for name in ('source.py','timeline.jsonl','summary.json','config.json')})
    (ROOT/'existing_evidence_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
