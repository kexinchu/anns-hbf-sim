"""Replay absolute per-slab GPU tariffs on E021's ordered page, slot and QD clock.

Run via the E022 lock. OUTDIR must be new. Times in BILLSCSV are milliseconds.
One row per (ref_run, case, path, i, j). The CSV repeats batch front_ms,
prep_ms and peak additional residency extra_bytes in both segment rows.
Each row bills cq_ms, free_ms, busy_ms and tail_ms for that segment only.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'E021_software-feed'
sys.path.insert(0, str(PRIOR / 'code'))
from test_service import call, validate, compile_engine

TRACE = ROOT / 'E016_batch-flow/results/gpu-001/raw'
REFS = ROOT / 'E019_continuous-feed/results/refs-001/raw'
MASKS = ROOT / 'E020_return-path/results/owners-001/raw'
GRAIN = 2048 * 256
WINDOW = 2
CAP = 2 * GRAIN
TARIFFS = ('front_ms', 'prep_ms', 'free_ms', 'busy_ms', 'cq_ms', 'tail_ms')
RUNS = ('main-001', 'confirm-001')


def compile_absolute(out):
    # E021's w[1] was a per-slab increment on top of a weighted batch time.
    # Set both batch times to zero and supply the absolute free time in w[1].
    # w[4] formerly carried a diagnostic subtotal of w[2] and was not scheduled.
    # Reuse it for the absolute busy floor. The clock still takes max(free,busy).
    src = (PRIOR / 'code/service.cpp').read_text()
    header = '../../E020_return-path/code/variable.hpp'
    assert src.count(header) == 1 and src.count('tt(frac*m[6])') == 1
    src = src.replace(header, str((PRIOR/'code'/header).resolve()))
    src = src.replace('tt(frac*m[6])', 'tt(frac*m[6]+w[4])')
    # Preserve the exact generated source with the run. No change to archives.
    with (out/'clock.cpp').open('x') as f:
        f.write(src)
    assert not (out/'clock.so').exists()
    return compile_engine(out/'clock.cpp', out/'clock.so')


def load_trace():
    with np.load(TRACE/'trace.npz') as archive:
        d = archive['data']
        base = int(d[:, 18].max() - archive['fixed_buffers'].sum())
    pages = np.memmap(TRACE/'pages.i32', '<i4', 'r')
    rows = json.loads((MASKS/'summary.json').read_text())['batches']
    ids = np.array([r['i'] for r in rows]).reshape(2, 16)
    assert np.all(d[ids, 2] == 64) and np.all(d[ids, 3] == 0)
    assert np.all(d[ids, 16].sum(1) == 9735)
    peak = int(d[ids, 13].max())
    assert np.all((d[ids, 13] > GRAIN) & (d[ids, 13] <= CAP))
    # Same E021 double-buffer peak budget. The input increment is for W2 as a whole.
    full = (base + 30_000_000 + 28*peak + (4 << 20) + (40 << 20) +
            2*(30_000_000 + 28*(CAP-peak)) + (4096 << 20))
    budget = {'full': full, 'span': full + 2*30_000_000}
    span = np.array([0] + [k.bit_length()-(k & -k).bit_length()+1 for k in range(1, 16)], 'u1')
    refs, lanes, counts = [], [], {}
    for rep, part in enumerate(ids):
        ref, mask = [], []
        for idx, i in enumerate(part):
            raw = rows[16*rep + idx]
            n, pos = int(d[i, 13]), int(d[i, 20])
            assert (raw['rep'], raw['lo'], raw['n']) == (rep, 64*idx, n)
            assert sha256(pages[pos:pos+n]).hexdigest() == raw['page_sha256']
            a = np.fromfile(REFS/f'64_{i}.i32', '<i4')
            b = np.fromfile(MASKS/f'{i}.mask.u8', 'u1')
            assert len(a) == len(b) == n and 0 < b.min() <= b.max() <= 15
            assert a.sum() == d[i, 15] and np.bitwise_count(b).sum() == d[i, 21]
            assert np.array_equal(np.bincount(b, minlength=16), raw['mask_hist'])
            counts[i] = np.add.reduceat(a, [0, GRAIN])
            ref.append(a)
            mask.append(b)
        refs.append(np.concatenate(ref))
        widths = span[np.concatenate(mask)]
        lanes.append({'full': np.full_like(widths, 4), 'span': widths})
    useful = d[ids, 21].astype(np.int64).sum(1)*1024
    assert (d[ids, 13].sum(), d[ids, 15].sum(), useful.sum()) == (31143678, 80870579, 68008274*1024)
    return d, ids, pages, refs, lanes, useful, counts, budget


def read_bills(path, ids):
    groups = defaultdict(dict)
    with path.open() as source:
        for row in csv.DictReader(source):
            name, mode, run = row['case'], row['path'], row['ref_run']
            assert mode in ('full', 'span') and run in RUNS
            assert re.fullmatch(r'[a-zA-Z0-9_.-]+', name)
            group = groups[run, name, mode]
            key = (int(row['i']), int(row['j']))
            assert key not in group, (name, mode, key)
            times = [float(row[k]) for k in TARIFFS]
            assert all(np.isfinite(times)) and min(times) >= 0 and times[2] > 0
            extra = int(row['extra_bytes'])
            assert extra >= 0
            scored = int(row['scored'])
            assert scored > 0
            group[key] = (*times, extra, scored)
    expected = {(i, j) for i in ids.ravel() for j in (0, 1)}
    assert groups
    for group, bills in groups.items():
        assert bills.keys() == expected, group
    return groups


def reference(run, path):
    folder = PRIOR / 'results' / run / 'raw'
    key = f'graph_{path}_2048_2_2_0_0'
    with np.load(folder/'timeline.npz') as z:
        log, stat = z[key], z[key+'_stat']
    with (folder/'grid.csv').open() as source:
        row, = [r for r in csv.DictReader(source) if r['key'] == key]
    return log, stat, row


def simulate(engine, trace, group, bill, multirun):
    run, case, path = group
    key = (run+'_' if multirun else '') + case + '_' + path
    d, ids, pages, refs, lanes, useful, counts, budget = trace
    metatables, works, logs, stats, latencies, fees = [], [], [], [], [], []
    for rep, part in enumerate(ids):
        meta, work = [], []
        for i in part:
            front, prep, _, _, _, _, extra, _ = bill[i, 0]
            meta.append([i, d[i, 13], d[i, 15], d[i, 20], front+prep+.010, 0., 0., prep, 0., len(work)])
            for j in (0, 1):
                f, p, free, busy, cq, tail, e, scored = bill[i, j]
                assert (front, prep, extra) == (f, p, e)
                assert scored <= counts[i][j]
                work.append([cq, free, tail, 0., busy, 0.])
                fees.append([front/2, prep/2, cq, tail, free, max(free, busy), scored, extra])
        m = np.array(meta, dtype='f8')
        w = np.array(work, dtype='f8')
        args = (m, w, pages, refs[rep], lanes[rep][path])
        log, stat = call(engine, GRAIN, CAP, WINDOW, args)
        validate(GRAIN, CAP, WINDOW, args, log, stat)
        latency = []
        for i in part:
            rows = log[log[:, 0] == i]
            np.testing.assert_array_equal(rows[:, 15], counts[i])
            latency.extend([rows[-1, 10] - rows[0, 2]]*64)
        latencies.append(latency)
        logs.append(log)
        stats.append(stat)
        metatables.append(m)
        works.append(w)
    log = np.concatenate(logs)
    stats = np.array(stats)
    latencies = np.array(latencies)
    fees = np.array(fees)
    front, prep, cq, tail, core, busy = fees[:, :6].sum(0)*1000/32
    scored = int(fees[:, 6].sum())
    extra = int(fees[:, 7].max())
    nbytes = budget[path] + extra
    wait, contention = log[:, 11:13].sum(0)*1000/32
    total = stats.sum(0)
    ms = total[0]
    avg = latencies.mean(1)
    bw = useful/stats[:, 0]/1e6
    wall = ms*1000/32
    assert abs(wall-(front+prep+10+cq+tail+core+wait+contention)) < 1e-4
    status = '+'.join(k for k, bad in [('memory', nbytes > 7*2**30), ('latency', max(avg) > 10)] if bad) or 'ok'
    wire = total[9]*3000/ms
    effective = useful.sum()/ms/1e6
    r = dict(key=key, case=case, ref_run=run, path=path, grain_mib=2048, groups=2, pool_mib=4096, w=2,
             status=status, passed=int(status == 'ok' and min(bw) > 1000), vram_gib=nbytes/2**30,
             extra_bytes=extra, recall=d[ids, 16].sum()/20480, qps=2048000/ms,
             qps0=1024000/stats[0, 0], qps1=1024000/stats[1, 0], mean_ms=latencies.mean(),
             mean0=avg[0], mean1=avg[1], p99_ms=np.percentile(latencies, 99),
             wire_gbs=wire, useful_gbs=effective, bw0=bw[0], bw1=bw[1], avg_qd=total[5]/ms, max_qd=stats[:, 7].max(),
             active_pct=100*total[1]/ms, blocked_pct=100*total[2]/ms, dry_pct=100*total[3]/ms,
             full_pct=100*total[4]/ms, active_util_pct=100*wire*ms/(3072*total[1]),
             payload_pct=100*effective/wire, link_useful_pct=100*effective/3072, front_us=front,
             prep_us=prep, cq_us=cq, tail_us=tail, post_us=cq+tail, score_us=core, busy_score_us=busy,
             wait_us=wait, contention_us=contention, wall_us=wall, pages_q=total[8]/2048,
             wire_MB_q=total[9]*3000/2048, useful_MB_q=useful.sum()/2048e6,
             scored=scored, hbm_payload_gbs=wire+scored*1024/ms/1e6)
    if case == 'control':
        source, original_stat, original = reference(run, path)
        # Columns 20:23 now contain busy, zero and free, with all release charges in tail.
        # All scheduling, time, occupancy and activity fields must be unchanged.
        check = [i for i in range(26) if i not in (20, 21, 22)]
        np.testing.assert_array_equal(log[:, check], source[:, check])
        np.testing.assert_array_equal(stats, original_stat)
        assert scored == 80870579 and not extra
        for field, value in r.items():
            if field in original and isinstance(value, (float, np.floating)):
                assert abs(value-float(original[field])) < 1e-7, (field, value, original[field])
        print('PASS E021 time boundaries and all pass statistics', run, path, flush=True)
    return r, log, stats, np.concatenate(metatables), np.concatenate(works)


def replay(out, bills):
    assert out.is_dir() and not (out/'timeline.npz').exists() and not (out/'grid.csv').exists()
    engine = compile_absolute(out)
    trace = load_trace()
    groups = read_bills(bills, trace[1])
    multirun = len({r for r, _, _ in groups}) > 1
    archive = {}
    started = time.monotonic()
    def run(group):
        return simulate(engine, trace, group, groups[group], multirun)
    with (out/'grid.csv').open('x') as sink, ThreadPoolExecutor(2) as ex:
        for idx, (row, log, stats, meta, work) in enumerate(ex.map(run, groups)):
            if not idx:
                writer = csv.DictWriter(sink, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            sink.flush()
            k = row['key']
            assert k not in archive
            archive.update({k: log, k+'_stat': stats, k+'_meta': meta, k+'_work': work})
            print(idx+1, len(groups), k, round(row['qps']), round(row['mean_ms'], 4),
                  round(row['useful_gbs'], 2), row['status'], row['passed'],
                  round(time.monotonic()-started, 2), flush=True)
    with (out/'timeline.npz').open('xb') as target:
        np.savez_compressed(target, **archive)


def check():
    """Supply unrounded original tariffs from E018, exercising all four controls."""
    pieces = np.load(ROOT/'E018_streaming-slots/results/sim-001/raw/pieces.npz')['geometric_64_2048']
    with TemporaryDirectory(prefix='e022-clock-') as temp:
        out = Path(temp)
        bills = out/'control.csv'
        with bills.open('x') as stream:
            writer = csv.writer(stream)
            writer.writerow(['case', 'path', 'ref_run', 'i', 'j', *TARIFFS, 'extra_bytes', 'scored'])
            for run in RUNS:
                with (PRIOR/'results'/run/'raw/calibration.csv').open() as source:
                    for r in csv.DictReader(source):
                        i, path = int(r['i']), r['mode']
                        if path not in ('full', 'span'):
                            continue
                        for p in pieces[pieces[:, 0] == i]:
                            writer.writerow(['control', path, run, i, int(p[1]), r['front_ms'], p[3],
                                             p[7], p[8], p[6], p[9], 0, int(p[11])])
        replay(out, bills)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, nargs='?')
    parser.add_argument('bills', type=Path, nargs='?')
    parser.add_argument('--check', action='store_true', help='test against E021 in a temporary directory')
    args = parser.parse_args()
    if args.check:
        check()
    elif args.out and args.bills:
        replay(args.out, args.bills)
    else:
        parser.error('supply OUTDIR BILLSCSV or --check')
