"""Verify bank stalls, prefix issue, completion, GPU dispatch and paired throughput."""
import argparse
import csv
import ctypes as ct
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from timing import timing

HERE = Path(__file__).resolve().parent
E031 = HERE.parents[1] / 'E031_spann-segment-submit'
sys.path.insert(0, str(E031 / 'verification'))
from heap import inputs, replay_heap

spec = importlib.util.spec_from_file_location('dispatch_oracle', E031 / 'verification/replay.py')
dispatch_oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch_oracle)
ARMS = (0, 262144)
MODES = ('parallel', 'fifo')


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def compile_oracle(tmp):
    location = Path(tmp) / 'bank_oracle.so'
    subprocess.run(['g++', '-O3', '-std=c++17', '-fPIC', '-shared', '-Wall', '-Wextra',
                    '-Werror', str(HERE / 'bank_heap.cpp'), '-o', str(location)], check=True)
    lib = ct.CDLL(str(location))
    ptr = ct.c_void_p
    lib.check_prefix.argtypes = [ct.c_int, ptr, ct.c_int, ptr, ptr, ptr, ptr, ptr, ct.c_int, ptr, ptr, ptr, ptr, ptr]
    lib.configure.argtypes = [ct.c_int, ptr]
    lib.batch_ledger.argtypes = [ptr]
    for name in ('check_prefix', 'configure', 'batch_ledger'):
        getattr(lib, name).restype = None
    lib.bank_fixture.argtypes = []
    lib.bank_fixture.restype = None
    lib.bank_fixture()
    return lib


def verify(raw, lib, full_heap, gpu_raw=None):
    summary = {(r['bank_mode'], int(r['grain']), r['rep']): r for r in read(raw / 'passes.csv')}
    gates = read(raw / 'gates.csv')
    counts = {}
    metrics = {}
    endpoints = {}
    pages_replayed = 0
    with np.load(raw / 'timeline.npz') as timeline:
        trials = timing(gpu_raw, timeline, gates, ARMS) if gpu_raw is not None else 0
        for rep in (0, 1):
            cuts, pg, refs, width = inputs(rep)
            # Recover controller resources directly from canonical application pages.
            # Key interleaving leaves channel selection independent of the bank switch.
            keys = np.asarray(pg % 1024, dtype='i4')
            sl, sub = slice(16*rep, 16*rep+16), slice(32*rep, 32*rep+32)
            for mode in MODES:
                for grain in ARMS:
                    tag = f'{mode}_{grain}'
                    meta, record = timeline[tag + '_meta'][sl], timeline[tag][sub]
                    stats = timeline[tag + '_stat'][rep]
                    perbank = timeline[tag + '_banks'][sl]
                    if mode == 'fifo':
                        np.testing.assert_array_equal(meta, timeline[f'parallel_{grain}_meta'][sl])
                        np.testing.assert_array_equal(timeline[tag+'_work'], timeline[f'parallel_{grain}_work'])
                    rows = sorted((r for r in gates if r['bank_mode'] == mode and int(r['grain']) == grain
                                   and int(r['rep']) == rep), key=lambda r: (int(r['batch']), int(r['ordinal'])))
                    latency, wall, ordered = dispatch_oracle.dispatch(meta, record)
                    first = [r for r in rows if int(r['ordinal']) == 0]
                    accepts = np.array([int(r['first_issue_tick']) for r in first])
                    earliest_gate = np.array([int(r['ready_tick']) for r in first])
                    starts = np.array([int(r['front_start_tick']) for r in first])
                    assert len(accepts) == 16 and np.all(starts <= earliest_gate)
                    assert np.all(earliest_gate <= accepts) and np.all(accepts <= perbank[:,0])
                    assert np.all(perbank[:,3] >= perbank[:,0] + 60_000_000)
                    if mode == 'parallel':
                        np.testing.assert_array_equal(accepts, perbank[:,0])
                        assert not np.any(perbank[:,1:3])
                    else:
                        assert (perbank[:,1:3] > 0).all()
                    if full_heap:
                        bank = np.empty((16,4), dtype='i8')
                        lib.configure(int(mode == 'fifo'), cuts.ctypes.data)
                        replay_heap(lib.check_prefix, (cuts, keys, refs, width), meta, record, stats, rows,
                                    timeline[tag + '_score_rx_ticks'][sub], timeline[tag + '_front_rx_ticks'][sl])
                        lib.batch_ledger(bank.ctypes.data)
                        np.testing.assert_array_equal(bank, perbank)
                        pages_replayed += len(keys)
                    assert float(stats[0]) == wall and int(stats[8]) == len(keys)
                    assert len(ordered) == 32
                    np.testing.assert_array_equal(ordered[::2,14] + ordered[1::2,14], np.diff(cuts))
                    assert np.isclose(ordered[:,15].sum(), refs.sum())
                    endpoints[mode,grain,rep] = (wall, latency, len(keys), int(perbank[:,1].sum()),
                                                 int(perbank[:,2].sum()))
                    media = dict(first_ready_us=earliest_gate, first_accept_us=accepts,
                                 first_sense_us=perbank[:,0], first_ack_us=perbank[:,3])
                    counts[mode,grain,rep] = {k:(ts-starts) / 3e6 for k,ts in media.items()}
        for mode in MODES:
            for grain in ARMS:
                for reps in ((0,), (1,), (0,1)):
                    wall, delays, n, stall, count = zip(*(endpoints[mode,grain,r] for r in reps))
                    durations = np.concatenate(delays)
                    nquery = len(durations) * 64
                    values = dict(ms=sum(wall), qps=1000*nquery/sum(wall),
                                  mean_ms=np.mean(durations), p99_ms=np.percentile(np.repeat(durations,64),99),
                                  pages=sum(n), wall_us_per_batch=sum(wall)*1000/len(durations),
                                  mean_bank_wait_us=sum(stall)/(sum(n)*3e6), bank_wait_pages=sum(count),
                                  bank_wait_pct=sum(count)*100/sum(n))
                    for field in counts[mode,grain,reps[0]]:
                        values[field] = np.mean(np.concatenate([counts[mode,grain,r][field] for r in reps]))
                    if mode == 'fifo':
                        assert sum(n) <= 1024 * sum(wall) / 0.020, 'single-sense bank capacity exceeded'
                    key = 'both' if len(reps)==2 else str(reps[0])
                    row = summary[mode,grain,key]
                    metrics[mode,grain,key] = values
                    for field, expected in values.items():
                        np.testing.assert_allclose(float(row[field]), expected, rtol=2e-12, atol=1e-8)
    contrasts = read(raw / 'contrasts.csv')
    assert len(contrasts) == 21 and len({(r['rep'],r['metric']) for r in contrasts}) == 21
    for row in contrasts:
        field, rep = row['metric'], row['rep']
        factor = {'qps':-1, 'p99_ms':1000}.get(field, 1)
        parallel, fifo = [factor*(metrics[m,0,rep][field]-metrics[m,262144,rep][field]) for m in MODES]
        np.testing.assert_allclose([float(row[k]) for k in ('parallel_gain','fifo_gain','gain_removed_by_fifo')],
                                   [parallel,fifo,parallel-fifo], atol=1e-7,rtol=1e-12)
    def gain(mode, field, factor):
        return (float(summary[mode,0,'both'][field]) - float(summary[mode,262144,'both'][field])) * factor
    paired = {mode: {'wall_gain_us_per_batch':gain(mode,'ms',1000/32),
                      'p99_gain_us':gain(mode,'p99_ms',1000)} for mode in MODES}
    paired['parallel_minus_fifo'] = {k:paired['parallel'][k]-paired['fifo'][k] for k in paired['fifo']}
    return dict(simulation=raw.parent.name, producer_trials_checked=trials, pages_independently_rescheduled=pages_replayed, paired=paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path, nargs='?', help='omit to run analytical heap fixture only')
    parser.add_argument('--heap', action='store_true', help='independently schedule all 4 × 31M requests')
    parser.add_argument('--gpu', type=Path, help='verify raw GPU samples against every projected gate')
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        oracle = compile_oracle(scratch)
        if args.raw is None:
            print('PASS two-mode analytical bank, channel, early-sense and receipt fixture')
        else:
            print(json.dumps(verify(args.raw, oracle, args.heap, args.gpu), indent=2))
