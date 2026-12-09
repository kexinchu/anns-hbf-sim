"""Re-audit saved native results; run existing EventLab component diagnostics.

No GPU timing is generated here. Component clocks are uncalibrated model clocks.
"""
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
MODEL = ROOT / 'hbf-abc-experiment-design-2026-11-24/execution/model'
sys.path.insert(0, str(MODEL))
from hbf_model import Config
from validate_trace import validate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rejected(fn):
    try:
        fn()
    except (AssertionError, KeyError):
        return True
    raise AssertionError('negative control was accepted')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', type=Path)
    args = ap.parse_args()
    shared = ROOT / 'hbf-abc-experiment-design-2026-11-24/execution/shared'
    base = shared / 'native-formal-v1/P3-quality4096'
    cfg = json.loads((base / 'config.json').read_text())
    summary = json.loads((base / 'summary.json').read_text())[0]
    assert digest(base / 'source.py') == cfg['source_sha256']
    ids = np.load(base / 'rep0.ids.npy')
    cand = np.load(base / 'rep0.candidates.npy')
    dist = np.load(base / 'rep0.dist.npy')
    start, count = cfg['args']['start'], cfg['args']['count']
    gt_path = shared / 'gt-v3/exact_l2_ids.npy'
    assert digest(gt_path) == cfg['sha256'][next(k for k in cfg['sha256'] if k.endswith('/exact_l2_ids.npy'))]
    gt = np.load(gt_path)[start:start+count]
    assert ids.shape == (count, 10) and cand.shape == (count, 64)
    assert np.isfinite(dist).all() and np.all(dist[:, 1:] >= dist[:, :-1])
    assert all(len(set(a)) == 10 and set(a) <= set(b) for a, b in zip(ids, cand))
    recall = np.array([len(set(a) & set(b))/10 for a, b in zip(ids, gt)])
    assert np.array_equal(recall, np.load(base / 'rep0.recall.npy'))
    assert abs(recall.mean() - summary['recall']) < 1e-12
    rows = [json.loads(x) for x in (base / 'timeline.jsonl').read_text().splitlines()]
    assert len(rows) == count // cfg['args']['batch']
    previous = 0
    for i, row in enumerate(rows):
        assert row['query_begin'] == start + i*32 and row['query_count'] == 32
        assert previous <= row['address_known_ps'] <= row['read_completed_ps'] <= row['completed_ps']
        pages = np.unique(cand[i*32:(i+1)*32].astype(np.int64)//2)
        assert hashlib.sha256(pages.tobytes()).hexdigest() == row['address_sha256']
        assert row['read_counters']['delivery_bytes'] == len(pages)*4096
        assert row['gpu_peak_allocated_bytes'] <= cfg['budget_bytes']
        previous = row['completed_ps']
    with gzip.open(base / 'rep0.first-window.events.jsonl.gz', 'rt') as f:
        events = [json.loads(line) for line in f]
    model_cfg = Config(**summary['model']['config'])
    trace_check = validate(events, model_cfg)
    bad = copy.deepcopy(events)
    request = next(r for r in bad if r['event'] == 'request')
    request['known_ps'] = request['submit_ps'] + 1
    negative = {'early_issue': rejected(lambda: validate(bad, model_cfg)),
                'missing_release': rejected(lambda: validate([r for r in events if r['event'] != 'release'], model_cfg))}
    gpu_ms = sum(summary['gpu_measured'][k] for k in ('search_ms', 'refine_ms'))
    read_ms = sum(r['read_completed_ps']-r['address_known_ps'] for r in rows)/1e9
    conditional_ms = summary['modeled_seconds']*1000
    assert abs(gpu_ms+read_ms-conditional_ms) < 1e-6
    report = {'scope': 'saved-result re-audit, not a new GPU or physical HBF measurement',
              'queries': count, 'recall_at_10': float(recall.mean()),
              'index_resident': cfg['index_resident'], 'external_address_stages_per_window': 1,
              'stage_claim_basis': 'source.py search/read/refine call structure; no native internal graph trace',
              'trace_first_window': trace_check, 'negative_controls': negative,
              'peak_allocated_bytes': summary['allocation_peak_bytes'],
              'gpu_phase_ms': gpu_ms, 'conditional_read_ms': read_ms,
              'conditional_total_ms': conditional_ms,
              'zero_read_cost_fixed_gpu_upper_speedup': conditional_ms/gpu_ms,
              'zero_read_cost_fixed_gpu_reduction_percent': read_ms/conditional_ms*100,
              'limitations': ['raw vectors unavailable locally: no fresh distance/GT recomputation',
                             'only first-window full media trace retained',
                             'one timing repetition for 4096 queries',
                             'not a saturated/tuned online serving result',
                             'capacity-miss CAGRA not implemented by this diagnostic'],
              'hardware_calibrated': False, 'performance_ready': False}
    (OUT / 'native-audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if args.probe:
        results = []
        # Same 1024 pages and same bytes. Dependent flag changes ready work only.
        data = ''.join(f'{i}\n' for i in range(1024))
        for qd, dep in [(1, 0), (64, 0), (64, 1)]:
            command = [str(args.probe.resolve()), '4096', str(qd), '0', str(dep)]
            run = subprocess.run(command, input=data, text=True, capture_output=True, timeout=180)
            name = f'qd{qd}-dep{dep}'
            (OUT / f'{name}.jsonl').write_text(run.stdout)
            (OUT / f'{name}.stderr').write_text(run.stderr)
            assert run.returncode == 0, run.stderr
            records = [json.loads(x) for x in run.stdout.splitlines()]
            requests, result = records[:-1], records[-1]
            assert len(requests) == 1024 and len({r['id'] for r in requests}) == 1024
            assert all(r['complete_ps'] >= r['submit_ps'] for r in requests)
            order = sorted(requests, key=lambda r:r['id'])
            if dep or qd == 1:
                assert all(b['submit_ps'] >= a['complete_ps'] for a,b in zip(order, order[1:]))
            else:
                assert sum(r['submit_ps'] == 0 for r in requests) == qd
            assert result['requests'] == 1024 and result['useful_bytes'] == 4194304
            assert result['peak'] == (1 if dep else qd)
            results.append(result)
        assert results[0]['elapsed_ps'] == results[2]['elapsed_ps']
        assert results[1]['elapsed_ps'] < results[0]['elapsed_ps']
        (OUT / 'component-audit.json').write_text(json.dumps({
            'scope': 'synthetic dependency/ready-work diagnostic; NOT CAGRA or materialization',
            'results': results, 'binary_sha256': digest(args.probe),
            'performance_ready': False, 'hardware_calibrated': False}, indent=2)+'\n')
        print(json.dumps(results, indent=2))
    files = [Path(__file__), base/'source.py', base/'config.json', base/'summary.json',
             base/'timeline.jsonl', base/'rep0.ids.npy', base/'rep0.candidates.npy',
             base/'rep0.dist.npy', gt_path, MODEL/'validate_trace.py', MODEL/'hbf_model.py',
             ROOT/'anns-hbf-sim/src/paper_curve_probe.cpp', ROOT/'anns-hbf-sim/docs/ACCEPTANCE.md']
    (OUT/'source-hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):digest(p) for p in files},indent=2)+'\n')


if __name__ == '__main__':
    main()
