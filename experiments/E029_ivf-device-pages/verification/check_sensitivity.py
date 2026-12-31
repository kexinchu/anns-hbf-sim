"""Reconstruct every wave in the E029 parameter sweep using independent credit events."""
import argparse
import csv
from functools import lru_cache
from heapq import heappop, heappush
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=4096)
def last_return(packed, sense_us, qd):
    pages = np.frombuffer(packed, dtype='<i4').tolist()
    # While any credit is free, all newly admitted requests can begin their bank wait at 'now'.
    # When credits are exhausted, advance to the first return. Earlier sense completions may
    # still reserve the channel and therefore must be processed before choosing that return.
    pending = []
    completions = []
    channel = [0]*16
    bank = {}
    now = 0

    def schedule_return():
        ready, ch = heappop(pending)
        end = max(ready,channel[ch]) + 64
        channel[ch] = end
        heappush(completions,end)

    for i,page in enumerate(pages):
        if i >= qd:
            while pending and (not completions or pending[0][0] <= completions[0]):
                schedule_return()
            now = heappop(completions)
        unit = page % 20_000
        ready = max(now,bank.get(unit,0)) + sense_us*3000
        bank[unit] = ready
        heappush(pending,(ready,page % 16))
    while pending:
        schedule_return()
    return max(channel)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(raw, sweep, replay=None):
    traces = {}
    rows = read_csv(raw/'batches.csv')
    with np.load(raw/'pages.npz') as d:
        for kind in ('code','raw'):
            pages = d[kind+'_pages']
            offsets = d[kind+'_offsets']
            traces[kind] = [pages[a:b].tobytes() for a,b in zip(offsets[:-1],offsets[1:])]
    results = read_csv(sweep)
    points = {(int(r['sense_us']),int(r['qd'])) for r in results}
    full = {'device','host','native_host'}
    assert points == {(s,q) for s in (5,20,80) for q in (128,512,20_000)}
    expected = {(s,q,int(r['trace_index'])) for s,q in points for r in rows if r['policy'] in full}
    seen = set()
    curves = {}
    default_rows = {int(r['trace_index']):r for r in read_csv(replay)} if replay else {}
    for row in results:
        sense, qd, idx = (int(row[k]) for k in ('sense_us','qd','trace_index'))
        src = rows[idx]
        assert (sense,qd,idx) not in seen
        seen.add((sense,qd,idx))
        for k in ('policy','pass','batch','nq'):
            assert row[k] == src[k]
        stage_ticks = []
        counts = []
        for kind in ('code','raw'):
            buf = traces[kind][idx]
            counts.append(len(buf)//4)
            ticks = last_return(buf,sense,qd)
            assert int(row[kind+'_ticks']) == ticks
            stage_ticks.append(ticks)
        media = sum(stage_ticks)
        assert int(row['peak_qd']) == min(qd,max(counts))
        assert int(row['active_ticks']) == media
        assert abs(int(row['software_ticks'])-float(src['sw_us'])*3000) < 2
        assert int(row['service_ticks']) == media+int(row['software_ticks'])
        key = (int(row['pass']),int(row['batch']),sense,qd)
        assert curves.setdefault(key,stage_ticks) == stage_ticks
        if default_rows and (sense,qd) == (20,20000):
            for k in ('service_ticks','software_ticks','active_ticks','peak_qd','code_ticks','raw_ticks'):
                assert int(default_rows[idx][k]) == int(row[k])
    assert seen == expected
    for (rep,b,sense,qd), pair in curves.items():
        for s,d in points:
            if s >= sense and d <= qd:
                slower = curves[rep,b,s,d]
                assert all(v <= other for v,other in zip(pair,slower))
    return dict(points=len(points),rows=len(seen),wave_checks=2*len(seen),
                default_batch_checks=len(seen)//len(points) if replay else None)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('sweep',type=Path)
    p.add_argument('--replay',type=Path,help='baseline replay_batches.csv')
    a = p.parse_args()
    print(json.dumps(audit(a.raw,a.sweep,a.replay),indent=2))
