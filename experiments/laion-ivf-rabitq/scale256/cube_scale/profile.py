"""Short fixed-256 CUDA-kernel captures for the three LAION scale points."""
import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

DEST = Path('build/cube_scale/profile')
SIZES = {1: (20, 32), 10: (200, 16), 30: (480, 4)}


def capture(n):
    import cupy as cp
    from phase_trace import FixturePages, SyncTrace
    from service import OUT, freeze, small
    from spill import Spill
    from stages import AddressCapture, Monitor, sample

    probe, b = SIZES[n]
    starts = 256 + b * np.random.default_rng(102426).choice(1024 // b, 12, replace=False)
    query_rows = np.concatenate([np.arange(start, start + b) for start in starts])
    monitor = Monitor()
    monitor.wait_idle()
    ep = Spill(n) if n == 30 else small(n)
    ep.params = {'fixed': (probe, 256)}
    if n == 30:
        ep.k = 512
        ep.freeze_short(probe)
        short = np.load(OUT / f'{n}m.p{probe}.k512.short.npy')[query_rows]
        ep.ext = FixturePages(ep.ext, np.unique(short[short >= ep.hot_rows] // 8))
        source = OUT / f'{n}m.p{probe}.k512.final.npz'
    else:
        freeze(ep, b, probe)
        source = OUT / f'{n}m.p{probe}.shared.npz'
    with np.load(source) as data:
        ep.raw = FixturePages(ep.raw, np.unique(data['ids'][query_rows] // 4))
    gold = np.load(OUT / f'{n}m.strict.answers.npy')
    ep.stream = SyncTrace(ep.stream)
    ep.hbf = AddressCapture()

    def run(start):
        ids, _, segments, _, _ = sample(ep, b, int(start), 'fixed')
        np.testing.assert_array_equal(ids, gold[start - 256:start - 256 + b])
        return segments.sum()

    for start in starts:
        run(start)
    monitor.wait_idle()
    first_poll = len(monitor.samples)
    base = [run(start) for start in starts]
    cp.cuda.runtime.profilerStart()
    for start in starts:
        cp.cuda.nvtx.RangePush(f'cube/{n}/{b}/{start}')
        run(start)
        cp.cuda.nvtx.RangePop()
    cp.cuda.runtime.profilerStop()
    ep.memory()
    monitor.finish()
    assert all(c == 0 for _, c in monitor.samples[first_poll:])
    (DEST / f'{n}m.base.json').write_text(json.dumps(dict(b=b, mean_unprofiled_ms=np.mean(base),
        stages_ms=base, starts=starts.tolist(), peak_gib=ep.peak / 2**30)))


def union_ns(intervals):
    total = last = 0
    for begin, end in sorted(intervals):
        total += max(0, end - max(last, begin))
        last = max(last, end)
    return total


def summarize():
    summaries = []
    details = []
    for n in SIZES:
        base = json.loads((DEST / f'{n}m.base.json').read_text())
        with sqlite3.connect(DEST / f'{n}m.sqlite') as db:
            ranges = db.execute("""SELECT n.start,n.end,COALESCE(n.text,s.value)
                FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
                WHERE COALESCE(n.text,s.value) LIKE 'cube/%' AND n.end IS NOT NULL""").fetchall()
            assert len(ranges) == len(base['starts'])
            times = []
            kernel_total = Counter()
            for begin, end, marker in ranges:
                assert int(marker.split('/')[-1]) in base['starts']
                spans = db.execute("""SELECT k.start,k.end,s.value
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                    WHERE k.start>=? AND k.end<=?""", (begin, end)).fetchall()
                assert len(spans) > 2
                times.append(union_ns([(x, y) for x, y, _ in spans]) / 1e6)
                for x, y, name in spans:
                    kernel_total[name] += (y - x) / 1e6
        for name, total in kernel_total.most_common():
            details.append(dict(n=n, b=base['b'], kernel=name, ms_per_batch=total/len(times)))
        assert kernel_total['exact'] > 0
        summaries.append(dict(n=n, b=base['b'], batches=len(times), kernel_union_ms=np.mean(times),
            unprofiled_gpu_sw_ms=base['mean_unprofiled_ms'], exact_kernel_ms=kernel_total['exact']/len(times),
            kernel_share=np.mean(times)/base['mean_unprofiled_ms'], peak_gib=base['peak_gib']))
    for name, data in [('kernel_summary', summaries), ('kernels', details)]:
        with (DEST / f'{name}.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('size', choices=['1','10','30','summary'])
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    if args.size == 'summary':
        summarize()
    else:
        capture(int(args.size))
