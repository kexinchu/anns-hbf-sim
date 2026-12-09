"""Recompute report tables remotely from raw, completed experiment outputs."""
from pathlib import Path
import collections
import json
import statistics as st
import sys

ROOT = Path(__file__).resolve().parent
result = {}
path = ROOT / 't2i/tuning.json'
if path.exists():
    rows = json.loads(path.read_text())['rows']
    groups = collections.defaultdict(list)
    for r in rows:
        if 'spec' in r:
            groups[(r['batch'], tuple(r['spec']))].append(r)
    result['t2i_calibration_by_config'] = [
        dict(batch=b, spec=list(spec), median_ms=st.median(r['wall_ms'] for r in rs),
             shape=rs[0]['partitions'][0]['shape'],
             geometric_useful_fraction=sum(r['useful_pairs'] for r in rs) / sum(r['tile_capacity_pairs'] for r in rs))
        for (b, spec), rs in groups.items()]
path = ROOT / 't2i/confirm.json'
if path.exists():
    data = json.loads(path.read_text())
    groups = collections.defaultdict(list)
    for r in data['rows']:
        groups[(r['batch'], r['label'])].append(r)
    table = []
    for (b, method), rows in groups.items():
        assert len(rows) == 3 * 2048 // b
        assert all(r['set_agreement'] for r in rows)
        times = [r['wall_ms'] for r in rows]
        entry = dict(batch=b, method=method, observations=len(rows), mean_ms=st.mean(times),
                     repeat_mean_ms=[st.mean(r['wall_ms'] for r in rows if r['repeat'] == rep) for rep in range(3)])
        if method.startswith('cut'):
            entry['spec'] = rows[0]['partitions'][0]['spec']
            entry['query_candidate_warp_shape'] = rows[0]['partitions'][0]['shape']
            entry['geometric_useful_fraction'] = sum(r['useful_pairs'] for r in rows) / sum(r['tile_capacity_pairs'] for r in rows)
            entry['mean_score_bytes'] = st.mean(r['score_bytes'] for r in rows)
            entry['mean_partial_top10_bytes'] = st.mean(sum(p['partial_top10_bytes'] for p in r['partitions']) for r in rows)
            stages = collections.defaultdict(list)
            for r in rows:
                assert len(r['partitions']) == 1
                for stage, value in r['partitions'][0]['stage_event_envelopes_ms'].items():
                    stages[stage].append(value)
            entry['mean_core_event_envelopes_ms'] = {k: st.mean(v) for k, v in stages.items()}
            entry['max_sampled_device_bytes'] = max(r['device_allocated_bytes'] for r in rows)
        table.append(entry)
    result['t2i_confirmation'] = table

for filename in ('pipeline.json', 'control.json'):
    path = ROOT / 't2i' / filename
    if not path.exists():
        continue
    data = json.loads(path.read_text())
    groups = collections.defaultdict(list)
    for r in data['rows']:
        key = (r['batch'], r.get('label', r.get('variant')), r.get('variant'), r['partition_policy'], r['parts'], r['nstreams'])
        groups[key].append(r)
    table = []
    for key, rows in groups.items():
        b, label, variant, policy, parts, streams = key
        assert len(rows) == 3 * 2048 // b
        table.append(dict(batch=b, label=label, variant=variant, policy=policy, parts=parts, streams=streams,
                          mean_ms=st.mean(r['wall_ms'] for r in rows), observations=len(rows),
                          max_sampled_device_bytes=max(r['device_allocated_bytes'] for r in rows)))
    result['t2i_' + path.stem] = table

path = ROOT / 'bigann/main-v2/results.json'
if path.exists():
    data = json.loads(path.read_text())
    result['bigann_complete'] = data['complete']
    result['bigann_source'] = str(path)
    result['bigann_choices'] = data['choices']
    groups = collections.defaultdict(list)
    for r in data['rows']:
        key = (r.get('scope'), r['batch'], r.get('label'), r.get('mode'))
        groups[key].append(r)
    table = []
    for key, rows in groups.items():
        scope, b, label, mode = key
        if scope == 'resident_confirmation':
            times = [x for r in rows for x in r['batch_graph_span_ms']]
            entry = dict(scope=scope, batch=b, label=label, observations=len(times), mean_ms=st.mean(times))
        else:
            times = [r['wall_ms'] for r in rows]
            entry = dict(scope=scope, batch=b, label=label, mode=mode, observations=len(times),
                         mean_ms=st.mean(times), query_count=rows[0]['query_count'],
                         aggregate_qps=sum(r['query_count'] for r in rows) / (sum(times) / 1000))
        table.append(entry)
    result['bigann_tables'] = table

sys.path.insert(0, str(ROOT / 'activity'))
from analyze_overlap import analyze
captures = sorted((ROOT / 't2i').glob('activity_*.jsonl')) + sorted((ROOT / 'bigann').glob('profile-*/activity.jsonl'))
result['activity_captures'] = []
for path in captures:
    measured = analyze(path)
    result['activity_captures'].append({k: measured[k] for k in (
        'source', 'source_sha256', 'scope', 'span_ms', 'interval_ms', 'complete_summary',
        'fully_contained_copy_bytes', 'outside_or_partial_records')})
    result['activity_captures'][-1]['host_staging'] = measured.get('host_staging')

target = ROOT / 'recomputed_summary.json'
target.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
