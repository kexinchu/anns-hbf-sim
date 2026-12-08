"""Audit raw live-search outputs and aggregate measured/model-clock results."""
import csv
import copy
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

P = Path(__file__).resolve().parent


def read(name):
    return [json.loads(x) for x in (P / name).read_text().splitlines()]


def audit_ledger(path, rows=None):
    if rows is None:
        rows = [json.loads(x) for x in path.read_text().splitlines()]
    states, seen = {}, set()
    inflight = frames = peak_reads = peak_frames = 0
    now = 0
    gpu_end = 0
    batch_start = None
    overlap = 0
    wave = 0
    last_time = 0
    for r in rows:
        t, typ, pid, rid = r['t_ps'], r['event'], r['page'], r['id']
        assert t >= now, 'event order'
        overlap += max(0, min(t, gpu_end) - now) if inflight else 0
        now = t
        if typ == 'wave_known':
            assert frames == 0 and inflight == 0 and t >= gpu_end, 'early next wave'
            wave += 1
        elif typ == 'read_issue':
            assert pid not in seen and rid not in states, 'duplicate read'
            seen.add(pid)
            states[rid] = [pid, 'issued']
            inflight += 1
            frames += 1
            peak_reads = max(peak_reads, inflight)
            peak_frames = max(peak_frames, frames)
            assert frames <= 2048, 'frame overflow'
        elif typ == 'read_done':
            assert states[rid] == [pid, 'issued'], 'bad HBF completion'
            states[rid][1] = 'read'
            inflight -= 1
        elif typ == 'frame_ready':
            assert states[rid] == [pid, 'read'], 'bad HBM visibility'
            states[rid][1] = 'ready'
        elif typ == 'score_start':
            assert states[rid] == [pid, 'ready'], 'score before visibility'
            states[rid][1] = 'scoring'
            if batch_start != t:
                assert t >= gpu_end, 'overlapping GPU batches'
                gpu_end = t + r['value']
                batch_start = t
        elif typ == 'score_done':
            assert states[rid] == [pid, 'scoring'] and t == gpu_end, 'bad score completion'
            states[rid][1] = 'done'
            frames -= 1
        elif typ == 'control_start':
            assert frames == 0 and t >= gpu_end, 'control before wave finish'
            gpu_end = t + r['value']
        elif typ == 'control_done':
            assert t == gpu_end, 'bad control completion'
        elif typ == 'query_done':
            assert not frames and not inflight and r['value'] == len(seen), 'unfinished query'
            last_time = t
        else:
            raise AssertionError(typ)
    assert last_time and all(s[1] == 'done' for s in states.values())
    assert peak_reads > 5 and overlap > 0, 'concurrency/overlap absent'
    return dict(file=path.name, pages=len(seen), rounds=wave,
                peak_inflight_pages=peak_reads, peak_frames=peak_frames,
                overlap_ps=overlap, latency_ps=last_time)


native = read('native_all.jsonl')
profile = {(r['query'], r['k']): r for r in native if r['rep'] == 0}
expected = {(q, k) for q in list(range(80, 88)) + list(range(112, 144)) for k in range(5)}
assert set(profile) == expected
equal_fields = ['ids', 'recall', 'pages', 'demand_pages', 'rounds']
for r in native:
    p = profile[r['query'], r['k']]
    assert all(r[f] == p[f] for f in equal_fields), ('native repeat mismatch', r['query'], r['k'])

sim = read('primary.jsonl')
assert len(sim) == 200 and {(r['query'], r['k']) for r in sim} == expected
for r in sim:
    p = profile[r['query'], r['k']]
    assert all(r[f] == p[f] for f in equal_fields), ('sim/native mismatch', r['query'], r['k'])
    assert 5 < r['peak_inflight_pages'] <= r['peak_frames'] <= 2048
    assert 0 < r['overlap_ps'] <= min(r['GPU_busy_ps'], r['HBF_outstanding_ps'])
    assert r['GPU_busy_ps'] <= r['latency_ps'] and r['HBF_outstanding_ps'] <= r['latency_ps']

ledger = audit_ledger(P / 'hbxim-ledger-q80-k0-r0.jsonl')
ledger_rows = read('hbxim-ledger-q80-k0-r0.jsonl')
negative_checks = []
for corruption in ['duplicate_read', 'score_before_HBM_visibility']:
    bad = copy.deepcopy(ledger_rows)
    if corruption == 'duplicate_read':
        at = next(i for i, r in enumerate(bad) if r['event'] == 'read_issue')
        bad.insert(at + 1, copy.deepcopy(bad[at]))
    else:
        at = next(i for i, r in enumerate(bad) if r['event'] == 'frame_ready')
        bad[at]['event'] = 'score_start'
        bad[at]['value'] = 1
    try:
        audit_ledger(P / 'in-memory-negative-fixture', bad)
    except AssertionError:
        negative_checks.append(corruption)
    else:
        raise AssertionError('corrupt ledger accepted: ' + corruption)
r0 = next(r for r in sim if r['query'] == 80 and r['k'] == 0)
for f in ['pages', 'rounds', 'peak_inflight_pages', 'peak_frames', 'overlap_ps', 'latency_ps']:
    assert ledger[f] == r0[f], ('ledger mismatch', f, ledger[f], r0[f])

summary = []
for k in range(5):
    rs = [r for r in sim if r['k'] == k]
    timed = [r for r in native if r['k'] == k and r['rep'] in (1, 2)]
    s = dict(k=k, queries=len(rs), recall=st.mean(r['recall'] for r in rs),
             native_ms=st.mean(r['wall_us'] for r in timed) / 1000,
             pages=st.mean(r['pages'] for r in rs),
             demand_pages=st.mean(r['demand_pages'] for r in rs),
             rounds=st.mean(r['rounds'] for r in rs),
             peak_reads_min=min(r['peak_inflight_pages'] for r in rs),
             simulator_execution_s=st.mean(r['simulator_wall_s'] for r in rs))
    for field in ['latency', 'score', 'merge', 'control', 'HBF_outstanding', 'GPU_busy', 'overlap']:
        s[field + '_ms'] = st.mean(r[field + '_ps'] for r in rs) / 1e9
    s['latency_median_ms'] = st.median(r['latency_ps'] for r in rs) / 1e9
    s['latency_max_ms'] = max(r['latency_ps'] for r in rs) / 1e9
    summary.append(s)
assert all(r['recall'] >= .95 for r in summary)
paired = []
lookup = {(r['query'], r['k']): r for r in sim}
for k in range(1, 5):
    pairs = [(lookup[q, 0], lookup[q, k]) for q in sorted({r['query'] for r in sim})]
    paired.append(dict(k=k, latency_wins=sum(b['latency_ps'] < a['latency_ps'] for a,b in pairs),
                       fewer_rounds=sum(b['rounds'] < a['rounds'] for a,b in pairs),
                       fewer_demand_pages=sum(b['demand_pages'] < a['demand_pages'] for a,b in pairs)))
audit = dict(native_rows=len(native), simulator_rows=len(sim), identical_search_results=True,
             aggregate_recall_gate=True, ledger=ledger, paired=paired,
             negative_ledger_checks_rejected=negative_checks)
controls = []
for k in (0, 4):
    crs = read('no-overlap/control%d.jsonl' % k)
    assert len(crs) == 8 and {r['query'] for r in crs} == set(range(112, 120))
    for r in crs:
        p = profile[r['query'], k]
        assert all(r[f] == p[f] for f in equal_fields)
        assert r['overlap_ps'] == 0 and r['overlap'] == 0
    ors = [lookup[r['query'], k] for r in crs]
    controls.append(dict(k=k, queries=8,
                         no_overlap_ms=st.mean(r['latency_ps'] for r in crs) / 1e9,
                         overlap_enabled_ms=st.mean(r['latency_ps'] for r in ors) / 1e9,
                         enabled_overlap_interval_ms=st.mean(r['overlap_ps'] for r in ors) / 1e9))
audit['overlap_control'] = controls
guard_rows = read('guard.jsonl') + read('no-overlap/guard.jsonl')
assert guard_rows and all(not r['foreign'] for r in guard_rows), 'GPU contention detected'
audit['GPU_guard'] = dict(samples=len(guard_rows), foreign_processes_detected=False,
                          own_processes=len({r['pid'] for r in guard_rows}))
(P / 'audit.json').write_text(json.dumps(audit, indent=2))
(P / 'summary.json').write_text(json.dumps(summary, indent=2))
with (P / 'summary.csv').open('w') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
print(json.dumps(dict(summary=summary, audit=audit), indent=2))
