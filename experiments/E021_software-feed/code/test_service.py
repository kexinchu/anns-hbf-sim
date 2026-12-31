"""T056 CPU-only regression tests. Run through the lock in handoff-service.md."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import ctypes
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
OLD = EXP / 'E020_return-path'


def compile_engine(src, dest):
    subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-O3',
                    '-fPIC', '-shared', str(src), '-o', str(dest)], check=True)
    engine = ctypes.CDLL(str(dest)).buffered
    engine.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 7
    engine.restype = ctypes.c_int
    return engine


def call(engine, grain, cap, arg, inputs):
    meta, work, pages, refs, lanes = inputs
    assert all(a.flags.c_contiguous for a in inputs)
    assert [a.dtype for a in inputs] == ['f8', 'f8', 'i4', 'i4', 'u1']
    assert len(work) == sum((int(row[1]) + grain-1)//grain for row in meta)
    assert len(refs) == len(lanes) == meta[:, 1].sum()
    log = np.full((len(work), 26), np.nan)
    stats = np.full(10, np.nan)
    pointers = [a.ctypes.data for a in (*inputs, log, stats)]
    assert engine(len(meta), grain, cap, arg, *pointers) == len(work)
    assert np.isfinite(log).all() and np.isfinite(stats).all()
    return log, stats


def validate(grain, cap, window, inputs, log, stats):
    meta, work, _, refs, lanes = inputs
    elapsed, active, blocked, dry, saturated, depth, peak, max_qd, n, transfer = stats
    assert 0 < transfer <= active <= elapsed
    assert abs(elapsed - (blocked+dry+saturated)) < 1e-9
    assert min(blocked, dry, saturated, depth) >= 0
    assert depth <= 20_000 * active + 1e-6
    assert 0 < peak <= cap and peak % grain == 0
    assert 0 < max_qd <= min(peak, 20_000) and n == len(refs)
    assert round(transfer * 3e9) == int(lanes.sum()) * 1024
    assert np.all(log[:, 13] % grain == 0)
    assert np.all((grain <= log[:, 13]) & (log[:, 13] <= peak))
    assert np.all((0 <= log[:, 24]) & (log[:, 24] <= max_qd))
    assert np.all(np.diff(log[:, 2:11], axis=1) >= 0)
    assert np.all(log[1:, 7] >= log[:-1, 10])
    assert log[-1, 10] == elapsed
    assert log[:, 14].sum() == n and log[:, 15].sum() == refs.sum()
    np.testing.assert_allclose(log[:, 9]-log[:, 8], log[:, 16]+log[:, 12],
                               atol=1e-12, rtol=0)
    assert np.all(log[:, 12] >= 0) and np.all(log[:, 9]-log[:, 8] <= log[:, 17]+1e-9)
    # Map from execution order to batch ordinal. Every completed batch
    # replenishes one admission regardless of which batch finished first.
    admits, completions = [], []
    cursor = 0
    for row in meta:
        groups = log[log[:, 0] == row[0]]
        count = int(row[1])
        np.testing.assert_array_equal(groups[:, 1], np.arange(len(groups)))
        assert len(groups) == (count+grain-1)//grain
        assert np.all(groups[:, 2:6] == groups[0, 2:6])
        ends = np.minimum(count, (np.arange(len(groups))+1)*grain)
        np.testing.assert_array_equal(groups[:, 14], np.diff(np.r_[0, ends]))
        np.testing.assert_array_equal(groups[:, 15], np.add.reduceat(
            refs[cursor:cursor+count], np.arange(0, count, grain)))
        assert groups[-1, 25] == count
        cursor += count
        admits.append(groups[0, 2])
        completions.append(groups[-1, 10])
    np.testing.assert_array_equal(admits, np.r_[np.zeros(window), sorted(completions)][:len(meta)])
    # Front, CQ and tail are serial with scoring. The HBF controller
    # operates concurrently, so add only the explicit GPU idle intervals.
    expected = meta[:, 4].sum() + work[:, [0, 2, 3]].sum() + log[:, [11, 12, 16]].sum()
    assert abs(elapsed-expected) < 3e-9 * (len(meta)+len(log))


def synthetic(old, current):
    rng = np.random.default_rng(21056)
    cases = pages_seen = 0
    # Include partial tails, one slot, capacities that do not divide
    # evenly, full and variable returns, and a saturated controller.
    for grain, cap, counts in [
        (1, 1, [1, 2, 3, 4, 1, 2]),
        (17, 48, [103, 3, 41, 29, 68, 19]),
        (257, 3*257, [511, 257, 42, 777, 1024, 1033]),
        (32768, 3*32768, [40189, 34000, 29999, 20501, 39001, 54293]),
    ]:
        n = sum(counts)
        pages = rng.integers(0, 7_500_000, n, dtype='i4')
        refs = rng.integers(1, 12, n, dtype='i4')
        for lanes in [np.full(n, 4, 'u1'), rng.integers(1, 5, n, dtype='u1')]:
            meta, work = [], []
            off = 0
            for k, count in enumerate(counts):
                meta.append([k+10, count, refs[off:off+count].sum(), off,
                             .001, .023, .046, 0, 0, len(work)])
                off += count
                for j in range(0, count, grain):
                    work.append([.003, .001, .004, 0, .002, .002])
            inputs = (np.array(meta, 'f8'), np.array(work, 'f8'), pages, refs, lanes)
            base = call(old, grain, cap, 0, inputs)
            for w in (1, 2, 3, 4, 6, 9):
                log, stats = call(current, grain, cap, w, inputs)
                validate(grain, cap, w, inputs, log, stats)
                if w == 2:
                    np.testing.assert_array_equal(log, base[0])
                    np.testing.assert_array_equal(stats, base[1])
                # All initial fronts take less than the first sense.
                first = [log[log[:, 0] == k+10, 3][0] for k in range(min(w, len(meta)))]
                np.testing.assert_allclose(first, np.arange(len(first))*.001, atol=1e-12)
                if grain == 32768:
                    assert stats[7] == 20000
                cases += 1
                pages_seen += n
    print('PASS synthetic', cases, 'cases,', pages_seen, 'pages, 8 W2 exact matches')


def archived(current):
    pages = np.memmap(EXP/'E016_batch-flow/results/gpu-001/raw/pages.i32', 'i4', 'r')
    pieces = np.load(EXP/'E018_streaming-slots/results/sim-001/raw/pieces.npz')['geometric_64_2048']
    trace = np.load(OLD/'results/primary-001/raw/timeline.npz')
    spans = np.array([0]+[m.bit_length()-(m & -m).bit_length()+1 for m in range(1, 16)], 'u1')
    repeats = pages_seen = 0
    for policy in ('full', 'span'):
        key = policy + '_main_0_0_0_1'
        for rep, meta in enumerate(np.split(trace[key+'_inputs'], 2)):
            work, refs, lanes = [], [], []
            for row in meta:
                i = int(row[0])
                assert row[9] == len(work)
                for p in pieces[pieces[:, 0] == i]:
                    work.append([p[6], p[16], p[9], 0, p[13]+p[14], p[15]])
                refs.append(np.fromfile(EXP/f'E019_continuous-feed/results/refs-001/raw/64_{i}.i32', 'i4'))
                if policy == 'span':
                    mask = np.fromfile(OLD/f'results/owners-001/raw/{i}.mask.u8', 'u1')
                    lanes.append(spans[mask])
                else:
                    lanes.append(np.full(int(row[1]), 4, 'u1'))
            inputs = (meta, np.array(work, 'f8'), pages, np.concatenate(refs), np.concatenate(lanes))
            grain, cap = 2048*256, 4096*256
            log, stats = call(current, grain, cap, 2, inputs)
            validate(grain, cap, 2, inputs, log, stats)
            np.testing.assert_array_equal(log, np.split(trace[key], 2)[rep])
            np.testing.assert_array_equal(stats, trace[key+'_stat'][rep])
            repeats += 1
            pages_seen += int(stats[8])
    assert pages_seen == 2*31_143_678
    print('PASS archived W2', repeats, 'passes,', pages_seen, 'pages, full and span exact matches')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', action='store_true', help='also replay the E020 primary W2 traces')
    args = parser.parse_args()
    with TemporaryDirectory(prefix='e021-service-') as d:
        old = compile_engine(OLD/'code/buffered.cpp', Path(d)/'old.so')
        current = compile_engine(HERE/'service.cpp', Path(d)/'current.so')
        synthetic(old, current)
        if args.archive:
            archived(current)
