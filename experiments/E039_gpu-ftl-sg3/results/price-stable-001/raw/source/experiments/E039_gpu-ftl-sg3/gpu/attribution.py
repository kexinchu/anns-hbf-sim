"""Separate direct-launch count synchronization from CUDA Graph launch effects."""
import argparse
import csv
import json
import multiprocessing
from pathlib import Path
import statistics
import time
import traceback

from bench import HERE, Fixture, Front, begin, env, now, sha


def run(out, device, inputs):
    import cupy as cp
    report = env(out, cp, inputs)
    report['code']['attribution.py'] = sha(Path(__file__))
    try:
        stream = cp.cuda.Stream(non_blocking=True)
        rows = []
        with stream:
            paired = Fixture(Front(cp, inputs))
            stable = Fixture(Front(cp, device/'production.npz'))
            start, stop = cp.cuda.Event(), cp.cuda.Event()
            for rep in range(2):
                def emit(fix, frozen, staged):
                    for b in range(16*rep, 16*rep+16):
                        fix.batch(b, frozen, staged)
                graphs = {}
                for name, f in [('resident_graph', paired), ('stable_graph', stable)]:
                    f.reset()
                    stream.begin_capture()
                    emit(f, f is paired, False)
                    graphs[name] = stream.end_capture()
                modes = ['staged_direct', 'resident_direct', 'resident_graph', 'stable_graph']
                for trial in range(-1, 3):
                    for mode in modes[trial:]+modes[:trial]:
                        fix = stable if mode == 'stable_graph' else paired
                        fix.reset()
                        stream.synchronize()
                        t = time.perf_counter_ns()
                        start.record(stream)
                        if mode in graphs:
                            graphs[mode].launch(stream)
                        else:
                            emit(fix, True, mode == 'staged_direct')
                        stop.record(stream)
                        stop.synchronize()
                        wall = time.perf_counter_ns()-t
                        elapsed = cp.cuda.get_elapsed_time(start, stop)
                        fix.check(11559448)
                        m = fix.marks.get().astype('i8')
                        front = (m[:, 0, 1]-m[:, 0, 0]).sum()
                        publish = (m[:, :, 2]-m[:, :, 1]).sum()
                        rows.append([mode, rep, trial, elapsed, wall, front, publish])
        with (out/'ablation.csv').open('x', newline='') as fp:
            table = csv.writer(fp)
            table.writerow('mode rep trial cuda_ms wall_ns front_ns publish_ns'.split())
            table.writerows(rows)
        report['medians_ms'] = {mode: [statistics.median(r[3] for r in rows
            if r[0] == mode and r[1] == rep and r[2] >= 0) for rep in range(2)] for mode in modes}
        report.update(status='completed', sha=sha(out/'ablation.csv'),
                      production_sha=sha(device/'production.npz'))
        print(report['medians_ms'])
    except BaseException:
        report.update(status='failed', failure=traceback.format_exc())
        raise
    finally:
        report['finished'] = now()
        (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--device', type=Path, default=HERE/'device-001')
    parser.add_argument('--inputs', type=Path, default=HERE/'reference-001/inputs.npz')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('run without -O')
    with begin(args.out):
        process = multiprocessing.get_context('spawn').Process(target=run, args=(args.out, args.device, args.inputs))
        process.start()
        process.join()
        if process.exitcode:
            raise SystemExit(process.exitcode)
