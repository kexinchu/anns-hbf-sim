"""T142. GPU functional proof, common-kernel paired timings, and raw SQ export."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import hashlib
import numpy as np

from device import Front, HERE, ROOT, G, U, blocks
from reference import directory, split, order, expand, sha, FROZEN

LIMIT = 20000
ROUNDS = (G+LIMIT-1)//LIMIT
MARKS = 4+2*ROUNDS
LOCK = ROOT / 'build/laion-ivf/scale/data/30m.gpu.lock'


def now():
    return datetime.now(timezone.utc).isoformat()


def query(*args):
    return subprocess.check_output(['nvidia-smi', *args, '--format=csv,noheader'], text=True).strip()


def begin(out):
    """Hold this file until all CUDA contexts and output validation have exited."""
    lock = LOCK.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    if query('--query-compute-apps=pid'):
        raise RuntimeError('another process is using GPU 0')
    out.mkdir()
    return lock


def env(out, cp, inputs):
    version = {str(p.relative_to(ROOT)): sha(p) for p in [
        HERE/'device.py', HERE/'reference.py', Path(__file__).resolve(),
        ROOT/'src/gpu_ftl.hpp', ROOT/'src/gpu_ftl.cu']}
    return dict(task='T142', gpu=query('--query-gpu=name,uuid,driver_version,memory.total,memory.used'),
                started=now(), code=version, inputs_sha=sha(inputs), command=sys.argv,
                cups=cp.__version__, numpy=np.__version__, cuda=cp.cuda.runtime.runtimeGetVersion(),
                python=sys.version, reserve=str(LOCK), threads={k: os.environ.get(k) for k in
                ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')})


class Fixture:
    """A finite, deliberately reversed completion source for isolated CPU/GPU costs."""
    def __init__(self, f):
        self.f = f
        cp = f.cp
        self.w = cp.zeros(2, 'u4')
        self.cq = cp.zeros((LIMIT, 4), 'u4')
        self.landed = cp.zeros((2, G), 'u4')
        self.marks = cp.zeros((16, 2, MARKS), 'u8')

    def reset(self):
        for a in (self.w, self.f.slots, self.landed, self.marks, self.f.err, *self.f.door):
            a.fill(0)

    def memory(self):
        return {k: getattr(self, k).nbytes for k in ('w', 'cq', 'landed', 'marks')}

    def mark(self, i, j, pos):
        self.f.launch('clock_mark', 1, self.marks, U((i*2+j)*MARKS+pos), threads=1)

    def batch(self, b, frozen, staged):
        f = self.f
        k = b % 16
        self.mark(k, 0, 0)
        f.plan(b, frozen=frozen, staged=staged)
        for j in range(2):
            self.mark(k, j, 1)
            f.publish(j, 2*k+j+1)
            self.mark(k, j, 2)
        for j in range(2):
            slot = f.slots[j]
            for r in range(ROUNDS):
                off = U(r*LIMIT)
                f.launch('issue_fixture', 1, slot, self.w, off, f.err, threads=1)
                f.launch('return_fixture', blocks(LIMIT), slot, f.sq[j], self.cq, self.w, off, f.err)
                self.mark(k, j, 3+2*r)
                f.launch('drain_fixture', blocks(LIMIT), slot, f.sq[j], self.cq, self.w, off, self.landed[j], f.err)
                f.launch('commit_fixture', 1, slot, self.w, off, f.err, threads=1)
                self.mark(k, j, 4+2*r)
            f.score_begin(j, 2*k+j+1)
            # No score workload in the fixture. The coordinator measures scoring.
            f.score_done(j, 2*k+j+1)
            self.mark(k, j, MARKS-1)

    def check(self, pages):
        f = self.f
        if f.err.get()[0] or f.slots.get()[:, 4].any() or self.w.get().tolist() != [pages, pages]:
            raise RuntimeError(f'bad queue {f.err.get()} {self.w.get()} {f.slots.get()}')


def validate(f, fix, out, inputs, frozen):
    cp = f.cp
    with np.load(inputs) as data:
        start, sizes, rank = (data[x] for x in ('start', 'sizes', 'rank'))
        if not frozen:
            assert 'ties' not in data and f.ties is None
    saved = {}
    checks = []
    stream = cp.cuda.get_current_stream()
    for rep in range(2):
        fix.reset()
        total = 0
        digest = hashlib.sha256()
        fp = (out/f'commands{rep}.bin').open('xb') if frozen else None
        try:
            for k in range(16):
                b = 16*rep+k
                fix.batch(b, frozen, False)
                stream.synchronize()
                # Post-execution audit only. Timed runs have no per-batch reads.
                assert int(f.err.get()[0]) == 0
                src, owners, _, _ = directory(rank[b], start, sizes)
                np.testing.assert_array_equal(f.owner.get(), owners)
                np.testing.assert_array_equal(f.src[:len(src)].get(), src)
                for j in range(2):
                    epoch = 2*k+j+1
                    n, t = map(int, f.header[j].get())
                    sq = f.sq[j][:n].get()
                    rng = f.ranges[j][:t].get()
                    door = f.door[j][:(n+255)//256].get()
                    np.testing.assert_array_equal(door[:, 0], np.minimum(256*np.arange(1, len(door)+1), n))
                    assert (door[:, 1] == epoch).all()
                    assert (fix.landed[j, :n].get() == epoch).all()
                    if frozen:
                        with np.load(FROZEN/'sq.npz') as ref:
                            expected = ref[f'sq-{b:02}-{j}']
                        saved[f'sq-{b:02}-{j}'] = rng
                        sq.tofile(fp)
                    else:
                        expected, _ = order(*split(src, j))
                    np.testing.assert_array_equal(rng, expected)
                    np.testing.assert_array_equal(sq, expand(expected, epoch))
                    digest.update(sq.tobytes())
                    total += n
                fix.check(total)
        finally:
            if fp:
                fp.close()
        assert total == 11559448
        if frozen:
            assert digest.hexdigest() == sha(inputs.parent/f'commands{rep}.bin')
        checks.append(dict(rep=rep, pages=total, sha=digest.hexdigest(), frozen=frozen))
    if frozen:
        np.savez_compressed(out/'ranges.npz', **saved)
    return checks


def negative(f, fix):
    """Each case poisons only its own fixture. A bad completion cannot free work."""
    results = {}
    def reject(name, bit):
        val = int(f.err.get()[0])
        if not val & bit:
            raise AssertionError((name, val, bit))
        results[name] = val

    def setup(issue=True):
        fix.reset()
        f.plan(0)
        f.publish(0, 1)
        if issue:
            f.launch('issue_fixture', 1, f.slots[0], fix.w, U(0), f.err, threads=1)
            f.launch('return_fixture', blocks(LIMIT), f.slots[0], f.sq[0], fix.cq, fix.w, U(0), f.err)

    setup()
    f.launch('issue_fixture', 1, f.slots[0], fix.w, U(0), f.err, threads=1)
    reject('overcredit', 65536)
    assert fix.w.get().tolist() == [LIMIT, 0]
    setup(False)
    before = f.sq[0].get()
    f.publish(0, 3)
    reject('overwriting_live_slot', 512)
    np.testing.assert_array_equal(f.sq[0].get(), before)
    setup(False)
    f.score_done(0, 1)
    reject('early_score_release', 32768)
    for name, col in (('status', 3), ('wrong_epoch', 2), ('wrong_destination', 1), ('duplicate', -1)):
        setup()
        if col == -1:
            fix.cq[1] = fix.cq[0]
        else:
            fix.cq[0, col] = U(80)
        f.launch('drain_fixture', blocks(LIMIT), f.slots[0], f.sq[0], fix.cq,
                 fix.w, U(0), fix.landed[0], f.err)
        f.launch('commit_fixture', 1, f.slots[0], fix.w, U(0), f.err, threads=1)
        reject(name, 4096 if col == -1 else 2048)
        assert fix.w.get().tolist() == [LIMIT, 0] and f.slots[0].get()[3] == 0
    fix.reset()
    tie = f.ties[0, 0, 0].get()
    f.ties[0, 0, 0] = 255
    f.plan(0)
    f.publish(0, 1)
    reject('illegal_tie', 32)
    assert not f.door[0].get().any()
    f.ties[0, 0, 0] = tie
    fix.reset()
    return results


def paired(out, fix):
    f = fix.f
    cp = f.cp
    stream = cp.cuda.get_current_stream()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    trials, cost = [], []
    with np.load(FROZEN/'sq.npz') as z:
        lengths = {k: int(z[k][:, 1].sum()) for k in z.files}
    for rep in range(2):
        def sequence(staged):
            for b in range(16*rep, 16*rep+16):
                fix.batch(b, True, staged)
        fix.reset()
        stream.begin_capture()
        sequence(False)
        graph = stream.end_capture()
        for trial in range(-1, 3):
            for staged in ((False, True) if trial%2 else (True, False)):
                fix.reset()
                stream.synchronize()
                wall = time.perf_counter_ns()
                start.record(stream)
                if staged:
                    sequence(True)
                else:
                    graph.launch(stream)
                stop.record(stream)
                stop.synchronize()
                wall = time.perf_counter_ns()-wall
                milliseconds = cp.cuda.get_elapsed_time(start, stop)
                fix.check(11559448)
                mode = 'staged' if staged else 'resident'
                trials.append([mode, rep, trial, milliseconds, wall, 16*int(staged), 128*int(staged)])
                marks = fix.marks.get().astype('i8')
                for k in range(16):
                    for j in range(2):
                        n = lengths[f'sq-{rep*16+k:02}-{j}']
                        m = marks[k, j]
                        span = (n+LIMIT-1)//LIMIT
                        cq = m[4:4+2*span:2] - m[3:3+2*span:2]
                        assert np.all(cq > 0)
                        assert m[2]>m[1] and (j or m[1]>m[0])
                        cost.append([mode, rep, trial, k, j, n, m[1]-m[0] if not j else 0,
                                     m[2]-m[1], cq.sum(), m[-1]-m[-2], span])
    for name, fields, rows in [
        ('trials', 'mode rep trial cuda_ms wall_ns scalar_waits scalar_d2h_bytes', trials),
        ('cost', 'mode rep trial batch group pages front_ns publish_ns drain_ns slot_ns rounds', cost),
    ]:
        with (out/f'{name}.csv').open('x', newline='') as file:
            w = csv.writer(file)
            w.writerow(fields.split())
            w.writerows(rows)


def run(out, inputs, cp, result):
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        f = Front(cp, inputs)
        fix = Fixture(f)
        result.update(memory={**f.memory, **fix.memory()})
        result['cases'] = negative(f, fix)
        result['frozen'] = validate(f, fix, out, inputs, True)
        paired(out, fix)
        stream.synchronize()
        result['gpu_after_timing'] = query('--query-gpu=temperature.gpu,power.draw,memory.used')
        result['pool_bytes'] = cp.get_default_memory_pool().total_bytes()
        with np.load(inputs) as a:
            np.savez_compressed(out/'production.npz', **{k: a[k] for k in ('start', 'sizes', 'rank')})
        p = Front(cp, out/'production.npz')
        stable = Fixture(p)
        result['stable'] = validate(p, stable, out, out/'production.npz', False)
        result['stable_memory'] = {**p.memory, **stable.memory()}
        stream.synchronize()
        result['pool_both_variants_bytes'] = cp.get_default_memory_pool().total_bytes()
        free, total = cp.cuda.runtime.memGetInfo()
        result['device_bytes_after_both_variants'] = total-free
        assert total-free < 7*2**30
        result['outputs'] = {p.name: sha(p) for p in sorted(out.iterdir())}


def main():
    if not __debug__:
        raise RuntimeError('run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--inputs', type=Path, default=HERE/'reference-001/inputs.npz')
    args = parser.parse_args()
    lock = begin(args.out)
    result = {}
    try:
        import cupy as cp
        result = env(args.out, cp, args.inputs)
        run(args.out, args.inputs, cp, result)
        result['status'] = 'completed'
    except BaseException:
        result.update(status='failed', failure=traceback.format_exc())
        raise
    finally:
        result.update(finished=now())
        (args.out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
        lock.close()
    print(json.dumps(result['frozen']+result['stable']))


if __name__ == '__main__':
    main()
