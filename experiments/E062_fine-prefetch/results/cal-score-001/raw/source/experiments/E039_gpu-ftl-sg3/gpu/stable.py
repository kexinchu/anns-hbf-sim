"""Standalone no-sidecar device SQ and per-group measurements for SG3."""
import argparse
import csv
import json
import multiprocessing
from pathlib import Path
import time
import traceback
import numpy as np

from bench import HERE, LIMIT, Fixture, Front, begin, env, now, sha
from reference import directory, split, order, expand


def execute(out, inputs, cp, report):
    with np.load(inputs) as z:
        assert set(z.files) == {'rank', 'start', 'sizes'}
        rank, start, sizes = (z[k] for k in ('rank', 'start', 'sizes'))
    lengths = {}
    packed = {}
    report['stable'] = []
    trials, cost = [], []
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        f = Front(cp, inputs)
        assert f.ties is None
        fix = Fixture(f)
        report['memory'] = {**f.memory, **fix.memory()}
        assert 'ties' not in report['memory']
        for rep in range(2):
            fix.reset()
            total = 0
            pairs = 0
            with (out/f'commands{rep}.bin').open('xb') as fp:
                for k in range(16):
                    b = 16*rep+k
                    fix.batch(b, False, False)
                    stream.synchronize()
                    src, owner, _, count = directory(rank[b], start, sizes)
                    pairs += count
                    np.testing.assert_array_equal(f.owner.get(), owner)
                    np.testing.assert_array_equal(f.src[:len(src)].get(), src)
                    for j in range(2):
                        epoch = 2*k+j+1
                        n, t = map(int, f.header[j].get())
                        assert n > 0 and t > 0 and not f.err.get()[0]
                        cmd, rng = f.sq[j][:n].get(), f.ranges[j][:t].get()
                        target, _ = order(*split(src, j))
                        np.testing.assert_array_equal(rng, target)
                        np.testing.assert_array_equal(cmd, expand(target, epoch))
                        assert (fix.landed[j, :n].get() == epoch).all()
                        door = f.door[j][:(n+255)//256].get()
                        np.testing.assert_array_equal(door[:, 0], np.minimum(256*np.arange(1, len(door)+1), n))
                        assert (door[:, 1] == epoch).all()
                        cmd.tofile(fp)
                        lengths[rep, k, j] = n
                        packed[f'sq-{b:02}-{j}'] = rng
                        total += n
                    fix.check(total)
            assert total == 11559448 and pairs == 49491635
            report['stable'].append(dict(rep=rep, pages=total, pairs=pairs,
                                         sha=sha(out/f'commands{rep}.bin'), frozen=False))
        assert report['stable'][0]['sha'] == report['stable'][1]['sha']
        np.savez_compressed(out/'ranges.npz', **packed)
        begin_event, end_event = cp.cuda.Event(), cp.cuda.Event()
        for rep in range(2):
            fix.reset()
            stream.begin_capture()
            for b in range(16*rep, 16*rep+16):
                fix.batch(b, False, False)
            graph = stream.end_capture()
            for trial in range(-1, 3):
                fix.reset()
                stream.synchronize()
                wall = time.perf_counter_ns()
                begin_event.record(stream)
                graph.launch(stream)
                end_event.record(stream)
                end_event.synchronize()
                wall = time.perf_counter_ns()-wall
                milliseconds = cp.cuda.get_elapsed_time(begin_event, end_event)
                fix.check(11559448)
                trials.append(['resident', rep, trial, milliseconds, wall, 0, 0])
                marks = fix.marks.get().astype('i8')
                for k in range(16):
                    for j in range(2):
                        n = lengths[rep, k, j]
                        m = marks[k, j]
                        span = (n+LIMIT-1)//LIMIT
                        cq = m[4:4+2*span:2] - m[3:3+2*span:2]
                        assert np.all(cq > 0) and m[2]>m[1] and (j or m[1]>m[0])
                        cost.append(['resident', rep, trial, k, j, n, m[1]-m[0] if not j else 0,
                                     m[2]-m[1], cq.sum(), m[-1]-m[-2], span])
        report['pool_bytes'] = cp.get_default_memory_pool().total_bytes()
        free, total = cp.cuda.runtime.memGetInfo()
        report['device_bytes_after_timing'] = total-free
        assert total-free < 7*2**30
    for name, fields, rows in [
        ('trials', 'mode rep trial cuda_ms wall_ns scalar_waits scalar_d2h_bytes', trials),
        ('cost', 'mode rep trial batch group pages front_ns publish_ns drain_ns slot_ns rounds', cost),
    ]:
        with (out/f'{name}.csv').open('x', newline='') as file:
            w = csv.writer(file)
            w.writerow(fields.split())
            w.writerows(rows)
    report['outputs'] = {p.name: sha(p) for p in sorted(out.iterdir())}


def run(out, inputs):
    import cupy as cp
    report = env(out, cp, inputs)
    report['code']['stable.py'] = sha(Path(__file__))
    try:
        execute(out, inputs, cp, report)
        report.update(status='completed', mode='stable without archived tie order')
        print(report['outputs'])
    except BaseException:
        report.update(status='failed', failure=traceback.format_exc())
        raise
    finally:
        report['finished'] = now()
        (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--inputs', type=Path, default=HERE/'device-001/production.npz')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('run without -O')
    with begin(args.out):
        process = multiprocessing.get_context('spawn').Process(target=run, args=(args.out, args.inputs))
        process.start()
        process.join()
        if process.exitcode:
            raise SystemExit(process.exitcode)
