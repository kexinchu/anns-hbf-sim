"""Validate captured EventLab ACK sequences on CUDA without timing the offline copies."""
import argparse
import csv
import json
import multiprocessing
from pathlib import Path
import traceback
import numpy as np
from bench import ROOT, HERE, begin, env, now, sha


def audit(out, device, runs, cp):
    code = '\n'.join((ROOT/'src'/s).read_text() for s in ('gpu_ftl.hpp', 'gpu_ftl_ack.cu'))
    mod = cp.RawModule(code=code, options=('-std=c++17',))
    replay = mod.get_function('replay_validation')
    check = mod.get_function('all_complete')
    n = 11559448
    details = []
    for rep, cases in enumerate(runs):
        if not cases:
            continue
        path = device/f'commands{rep}.bin'
        digest = sha(path)
        assert digest == json.loads((device/'summary.json').read_text())['outputs'][path.name]
        sq = cp.asarray(np.memmap(path, '<u4', 'r').reshape(n, 4))
        for case in cases:
            raw = case/'ack.u32'
            with (case/'groups.csv').open() as fp:
                grouped = list(csv.DictReader(fp))
            ordered = sorted(grouped, key=lambda r: (int(r['batch']), int(r['group'])))
            assert len(ordered) == 32
            counts = []
            for i, row in enumerate(ordered):
                assert int(row['batch'])*2+int(row['group']) == i
                values = [int(row[k]) for k in ('first', 'last', 'ready', 'start', 'core', 'done', 'end')]
                assert values == sorted(values)
                if i >= 2:
                    assert int(ordered[i-2]['end']) <= int(row['first'])
                counts.append(int(row['pages']))
            assert sum(counts) == n and all(0 < x <= 524288 for x in counts)
            starts = cp.asarray(np.cumsum([0]+counts, dtype='<u4'))
            ack = cp.asarray(np.memmap(raw, '<u4', 'r'))
            assert ack.size == n
            seen = cp.zeros(n, 'u4')
            landed = cp.zeros(n, 'u4')
            count = cp.zeros(32, 'u4')
            first = cp.full(32, n, 'u4')
            last = cp.zeros(32, 'u4')
            err = cp.zeros(1, 'u4')
            replay(((n+255)//256,), (256,), (sq, ack, starts, np.uint32(n), seen, landed, count, first, last, err))
            check((1,), (32,), (starts, count, first, last, err))
            code = int(err.get()[0])
            if code:
                raise RuntimeError(f'bad acknowledgement sequence {raw} 0x{code:x}')
            details.append(dict(case=str(case), rep=rep, pages=n, sq_sha=digest, ack_sha=sha(raw),
                                groups_sha=sha(case/'groups.csv'), first=first.get().tolist(),
                                last=last.get().tolist(), errors=code))
    assert details
    (out/'checks.json').write_text(json.dumps(details, indent=2)+'\n')
    return details


def run(a):
    result = {}
    try:
        import cupy as cp
        result = env(a.out, cp, a.device/'summary.json')
        result['code']['src/gpu_ftl_ack.cu'] = sha(ROOT/'src/gpu_ftl_ack.cu')
        result['code']['bench.py'] = sha(HERE/'bench.py')
        result['code']['ack_check.py'] = sha(Path(__file__).resolve())
        checks = audit(a.out, a.device, (a.rep0, a.rep1), cp)
        result.update(status='completed', cases=len(checks), sha=sha(a.out/'checks.json'))
    except BaseException:
        result.update(status='failed', failure=traceback.format_exc())
        raise
    finally:
        result['finished'] = now()
        (a.out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
        print(result.get("status"), result.get("cases"), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--device', type=Path, required=True)
    p.add_argument('--rep0', nargs='+', type=Path)
    p.add_argument('--rep1', nargs='+', type=Path)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError('run without -O')

    with begin(a.out):
        process = multiprocessing.get_context('spawn').Process(target=run, args=(a,))
        process.start()
        process.join()
        if process.exitcode:
            raise SystemExit(process.exitcode)
