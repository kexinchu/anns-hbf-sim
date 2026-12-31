"""Match CUDA audit reports to raw controller ACK traces without invoking CUDA."""
import argparse
import json
from pathlib import Path

import numpy as np

from ledger import H, N, ROOT, digest, rows


def read(p):
    return json.loads(p.read_text())


def verify(folder):
    gpu = H.parent / 'gpu'
    manifest = read(folder / 'summary.json')
    checks = read(folder / 'checks.json')
    assert manifest['status'] == 'completed'
    assert digest(folder / 'checks.json') == manifest['sha']
    assert manifest['cases'] == len(checks) and manifest['started'] <= manifest['finished']
    for file in ('src/gpu_ftl_ack.cu', 'src/gpu_ftl.hpp', 'ack_check.py'):
        assert digest((ROOT if '/' in file else gpu) / file) == manifest['code'][file]
    results = []
    for row in checks:
        case = (ROOT / row['case']).resolve()
        run = case.relative_to(H.parent / 'results').parts[0]
        receipt = read(H.parent / 'results' / run / 'run.json')
        assert receipt['status'] == 'completed' and receipt['exit_code'] == 0
        rep = row['rep']
        assert rep in (0, 1) and row['errors'] == 0 and row['pages'] == N
        assert rep == read(case / 'stats.json')['rep']
        for name, field in (('ack.u32', 'ack_sha'), ('groups.csv', 'groups_sha')):
            f = case / name
            assert digest(f) == row[field] == receipt['raw_sha256'][str(f.relative_to(ROOT))]
        live = run.startswith('live-')
        stable = run.startswith('stable-') or (live and not read(case / 'live.json').get('frozen', True))
        device = gpu / ('stable-001' if stable else 'device-001')
        src = read(H / ('stable-001.json' if stable else 'source-001.json'))
        assert manifest['inputs_sha'] == digest(device / 'summary.json')
        cmd = case / 'consumed.bin' if live else case.parent / 'input' / f'commands{rep}.bin'
        assert receipt['raw_sha256'][str(cmd.relative_to(ROOT))] == row['sq_sha']
        assert src['passes'][rep]['expected_sq_sha256'] == row['sq_sha']
        groups = sorted(rows(case / 'groups.csv'), key=lambda g: (g['batch'], g['group']))
        assert len(groups) == len(row['first']) == len(row['last']) == 32
        acks = np.memmap(case / 'ack.u32', '<u4', 'r')
        assert acks.size == N and acks.max() < N
        # Invert the permutation. A duplicate ticket necessarily leaves a hole.
        inv = np.full(N, -1, 'i4')
        for off in range(0, N, 500_000):
            arr = acks[off:off + 500_000]
            inv[arr] = np.arange(off, off + arr.size, dtype='i4')
        assert inv.min() == 0
        pos = 0
        for i, g in enumerate(groups):
            stop = pos + g['pages']
            where = inv[pos:stop]
            assert int(where.min()) == row['first'][i]
            assert int(where.max()) == row['last'][i]
            if i >= 2:
                assert row['last'][i - 2] < row['first'][i]
            pos = stop
        assert pos == N
        results.append(dict(run=run, case=case.name, rep=rep, ack_sha=row['ack_sha']))
    assert len({(r['run'], r['case']) for r in results}) == len(results)
    return dict(gpu=folder.name, manifest_sha256=digest(folder / 'summary.json'), cases=results)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', nargs='+', type=Path)
    reports = [verify(folder.resolve()) for folder in parser.parse_args().audit]
    n = sum(len(item['cases']) for item in reports)
    print(json.dumps(dict(cases=n, pages=n*N, group_extrema=64*n, reports=reports), indent=2))
