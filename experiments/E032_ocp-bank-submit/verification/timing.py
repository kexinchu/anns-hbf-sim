"""Reconstruct GPU generation costs and the relative visibility of each segment."""
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

E031 = Path(__file__).resolve().parents[2] / 'E031_spann-segment-submit'
E030 = E031.parent / 'E030_spann-fused-submit'


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def timing(raw, timeline, gates, grains):
    def group(row):
        return tuple(int(row[k]) for k in ('batch', 'trial', 'grain'))
    selected = [r for r in rows(raw / 'timing.csv') if int(r['grain']) in grains]
    x = {group(r):r for r in selected}
    expected = {(b,t,g) for b in range(32) for t in range(7) for g in grains}
    assert set(x) == expected and len(x) == len(selected)
    releases = defaultdict(list)
    for r in rows(raw / 'releases.csv'):
        if int(r['grain']) in grains:
            releases[group(r)].append(r)
    assert set(x) == set(releases)
    legacy = {group(r):r for r in rows(E031 / 'results/confirm-001/raw/timing.csv')}
    with np.load(E030 / 'results/confirm-indexed-001/raw/timeline.npz') as a:
        base = a['projected_span_meta']
    ordered = defaultdict(list)
    for row in gates:
        ordered[row['bank_mode'],int(row['batch']),int(row['grain'])].append(row)
    factor = 14.56128 / 67
    modes = {r['timing_source'] for r in gates}
    assert len(modes) == 1 and modes.issubset({'frozen_E031_cuda', 'fresh_E032_cuda','fresh_E032_cuda_co_resident'})
    frozen = 'frozen_E031_cuda' in modes
    for b in range(32):
        old = np.median([float(legacy[b,t,0]['production_event_us']) for t in range(7)])
        whole = np.array([float(x[b,t,0]['production_event_us']) for t in range(7)])
        for g in grains:
            num = int(base[b,1])
            cuts = (list(range(g,num,g)) if g else []) + [num]
            differences, leads = [], []
            for t,wcost in enumerate(whole):
                rec = x[b,t,g]
                r = sorted(releases[b,t,g], key=lambda r:int(r['ordinal']))
                assert [int(a['ordinal']) for a in r] == list(range(len(cuts)))
                assert [int(a['start_page']) for a in r] == [0] + cuts[:-1]
                assert [int(a['end_page']) for a in r] == cuts
                stamp = np.array([int(a['stamp_ns']) for a in r], dtype='i8')
                start = int(rec['start_ns'])
                end = int(rec['graph_end_ns'])
                assert stamp[-1] == int(rec['last_ready_ns']) <= end and stamp[0] > start
                assert np.all(np.diff(stamp)>0) and all(a['epoch'] == rec['epoch'] for a in r)
                np.testing.assert_array_equal([float(a['ready_us']) for a in r], (stamp-start)/1000)
                w = x[b,t,0]
                w_tail = (int(w['graph_end_ns']) - int(w['last_ready_ns'])) / (int(w['graph_end_ns'])-int(w['start_ns']))
                cost = float(rec['production_event_us'])
                assert min(cost,wcost) > 0
                tail = max(0., cost * (end-stamp[-1])/(end-start) - wcost*w_tail)
                differences.append(cost-wcost)
                leads.append(cost*(stamp[-1]-stamp)/(end-start) + tail)
            absolute_adjustment = 0. if frozen else np.median(whole)-old
            price = (absolute_adjustment+np.median(differences))*factor
            gpu_duration_ms = base[b,4]+price/1000
            gpu_ticks = int(np.floor(gpu_duration_ms * 3e9+.5))
            lead_ticks = np.floor((base[b,7]*1000+factor*np.median(leads,axis=0))*3e6+.5).astype('i8')
            for mode in ('parallel','fifo'):
                bills = sorted(ordered[mode,b,g], key=lambda r:int(r['ordinal']))
                assert len(bills) == len(cuts)
                assert [int(r['end_page']) for r in bills] == cuts
                np.testing.assert_allclose(float(timeline[f'{mode}_{g}_meta'][b,4]), gpu_duration_ms, atol=1e-12,rtol=0)
                np.testing.assert_allclose([int(r['ready_delay_tick']) for r in bills], gpu_ticks-lead_ticks, atol=1,rtol=0)
                assert all(int(r['ready_tick']) == int(r['front_start_tick'])+int(r['ready_delay_tick']) for r in bills)
    result = dict(trials=len(x), timing_source=next(iter(modes)))
    if 'fresh_E032_cuda_co_resident' in modes:
        run = json.loads((raw.parent/'run.json').read_text())
        assert run['status']=='completed' and run['environment']['reservation_mode']=='gpu-shared-timing'
        sample = raw/'gpu-process-samples.txt'
        pinned = {Path(k).name:v for k,v in run['raw_sha256'].items()}
        assert hashlib.sha256(sample.read_bytes()).hexdigest()==pinned[sample.name]
        resident = {int(line.split(',')[0]) for line in run['environment']['co_resident_compute_processes'].splitlines()
                    if line.strip()}
        assert resident
        lines = sample.read_text().splitlines()
        header = next(line for line in lines if line.startswith('#Date')).lstrip('#').lower().split()
        per_process = {pid: [] for pid in resident}
        samples = set()
        for line in lines:
            fields = line.split()
            if not fields or not fields[0].isdigit() or len(fields) < len(header):
                continue
            row = dict(zip(header,fields))
            samples.add((row['date'],row['time']))
            if row['pid'].isdigit() and int(row['pid']) in resident:
                per_process[int(row['pid'])].append(row['sm'])
        assert samples and all(per_process.values()), 'co-resident activity log incomplete'
        result['pmon_intervals'] = len(samples)
        result['resident_sm'] = {}
        for pid,values in per_process.items():
            observed = [int(v) for v in values if v.isdigit()]
            result['resident_sm'][pid] = dict(samples=len(values), recorded=len(observed),
                    nonzero=sum(v>0 for v in observed), peak_pct=max(observed,default=None))
    return result
