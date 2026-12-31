"""Validate NAND program-error recovery underneath host refresh relocation."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


PAGE = 4096
STRIDE = 64


def scenario(server, directory, name, page=None, kind='reusable', count=1, spares=1, pool=True, buffer_pages=None):
    pages = [0, 1, STRIDE, STRIDE * 2]
    image, payload, trace = [directory / (name + suffix) for suffix in ('.pages', '.payload', '.trace')]
    image.write_text(''.join(f'{p}\n' for p in pages))
    data = {p: b''.join(hashlib.sha512(f'{p},{s}'.encode()).digest() for s in range(64)) for p in pages}
    payload.write_bytes(b''.join(data[p] for p in pages))
    cmd = [server, str(image), '--ftl', '2', '2', '1', '2720000', '20000000', '100000000', '1',
           '--retention','86400000000000000','85000','1040','--device-spares-per-bank',str(spares)]
    if pool:
        cmd.extend(['--pool','1'])
    if buffer_pages is not None:
        cmd.extend(['--replay-buffer-pages',str(buffer_pages)])
    if page is not None:
        cmd.extend(['--program-fault',str(page),kind,str(count)])
    def read(ids):
        return f'READ rolling {len(ids)} ' + ' '.join(f'{p*PAGE} {PAGE}' for p in ids)
    snapshot = ['DRAIN', 'MAP 0', 'MEDIA-MAP 0', 'FTL', 'RECOVERY', 'RET-LATE']
    phases = [[0,1,STRIDE], [0,STRIDE*2], [STRIDE,STRIDE*2], [0,1,STRIDE,STRIDE*2]]
    commands = ['RECOVERY', 'REPLAY-BUFFER', 'WEAR']
    for ids in phases:
        commands += [read(ids), *snapshot]
    commands += ['WEAR', 'RD-PHYS', 'QUIT']
    proc = subprocess.run(cmd, text=True, capture_output=True, input='\n'.join(commands)+'\n',
                          env={**os.environ, 'HBF_PAYLOAD_IMAGE':str(payload), 'HBF_FTL_TRACE':str(trace)}, timeout=45)
    rows = [line.split() for line in proc.stdout.splitlines()]
    events = [line.split() for line in trace.read_text().splitlines()]
    def values(tag):
        return [list(map(int,r[1:])) for r in rows if r[0] == tag]
    fails = [r for r in events if r[0] == 'PROGRAM-FAIL']
    commits = [r for r in events if r[0] == 'COMMIT']
    assert len(fails) <= count and all(int(r[1]) == page for r in fails)
    resident, capacity = values('REPLAY-BUFFER')[0]
    assert 0 <= resident <= capacity == (1024 if buffer_pages is None else buffer_pages) * PAGE
    insufficient = buffer_pages is not None and page is not None and buffer_pages < page // STRIDE + 1
    if spares == 0 and kind == 'unusable':
        assert proc.returncode == 0 and fails and not commits, proc.stderr
        assert all(row[1] == 0 for row in values('MEDIA-MAP'))
        errors = [r for r in rows if r[0] == 'PAGE-ERROR']
        good = [r for r in rows if r[0] == 'PAGE']
        assert all(int(r[1]) // PAGE in (0, STRIDE, STRIDE*2) and r[-1] == 'RefreshSpareExhausted' for r in errors)
        assert errors and len(good) + len(errors) == sum(map(len, phases))
        assert sum(int(r[1]) == PAGE for r in good) == sum(1 in phase for phase in phases)
        assert all(bytes.fromhex(r[4]) == data[int(r[1]) // PAGE] for r in good)
        return dict(retired=True, faults=len(fails), commits=0, unavailable=len(errors), successful=len(good))
    if count > 3 or insufficient:
        assert proc.returncode != 0 and fails and not commits, (proc.stderr, fails, commits)
        assert 'HBF request failed' in proc.stderr and not values('MEDIA-MAP'), proc.stderr
        if insufficient:
            assert 'MissingRecoveryData' in proc.stderr
        return dict(terminal=True, faults=len(fails), commits=len(commits), error=proc.stderr.strip())
    assert proc.returncode == 0, proc.stderr
    returned = Counter()
    for r in rows:
        if r[0] != 'PAGE':
            continue
        p, offset = divmod(int(r[1]), PAGE)
        assert offset == 0 and int(r[2]) == PAGE and bytes.fromhex(r[4]) == data[p]
        returned[p] += 1
    assert returned == Counter(p for ids in phases for p in ids)
    assert values('RECOVERY')[0] == [0]*6
    assert len(fails) == (count if page is not None else 0)
    ftl = values('FTL')[-1]
    faults, tasks, passes, replay_writes, physical, copied = values('RECOVERY')[-1]
    issued = [e for e in events if e[:2] == ['NAND','program-issue']]
    erased = [e for e in events if e[:2] == ['NAND','erase-finish']]
    other_channel_senses = sum(e[:2] == ['NAND','sense-issue'] and int(e[4]) == 1 for e in events)
    assert other_channel_senses == 1 and all(int(e[1]) == 0 for e in commits), 'cross-channel cache eviction'
    assert faults == len(fails) and len(issued) == physical and copied == ftl[2]
    assert len(erased) == ftl[3] == values('WEAR')[-1][1] - values('WEAR')[0][1]
    assert len(commits) == ftl[0] >= 2 and ftl[1] == copied == 3 * ftl[0] and ftl[-1] == 0
    assert values('RET-LATE')[-1] == [ftl[0],0,0]
    if page is not None:
        assert tasks >= 1 and passes >= 1 and replay_writes >= 1 and physical > copied
        assert physical - copied == (page // STRIDE + 1) * count
        assert len(erased) == len(commits) + count
    else:
        assert tasks == passes == replay_writes == 0 and physical == copied
    nominal, actual = values('MAP'), values('MEDIA-MAP')
    if kind == 'unusable':
        # Device replacement stays in the same channel/die/bank, below the
        # host slot mapping. Never reuse the failed silicon after detection.
        assert any(n[5] != a[5] for n,a in zip(nominal,actual))
        assert all(n[:5] == a[:5] and n[6:] == a[6:] for n,a in zip(nominal,actual))
        fail_at = int(fails[0][3])
        failed = next(e[4:8] for e in events if e[:2] == ['NAND','program-finish'] and int(e[2]) == fail_at)
        assert not any(e[4:8] == failed and int(e[2]) > fail_at for e in events
                       if e[:2] in (['NAND','program-issue'],['NAND','erase-issue'],['NAND','sense-issue']))
    else:
        assert nominal == actual
    return dict(terminal=False, returned=sum(returned.values()), commits=len(commits),
                ftl=ftl, recovery=values('RECOVERY')[-1], nominal=nominal[:2], physical=actual[:2],
                unrelated_channel_senses=other_channel_senses,
                first_commit_ps=int(commits[0][3]), final_foreground_time_ps=values('READ')[-1][0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    server = str(args.server.resolve())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        result = {}
        for name, options in dict(baseline={}, reusable_page0=dict(page=0), reusable_middle=dict(page=STRIDE),
                  unusable_middle=dict(page=STRIDE,kind='unusable'),
                  unusable_last_no_pool=dict(page=STRIDE*2,kind='unusable',pool=False),
                  exhausted_spare=dict(page=STRIDE,kind='unusable',spares=0),
                  exact_replay_capacity=dict(page=STRIDE,buffer_pages=2),
                  insufficient_replay_capacity=dict(page=STRIDE,buffer_pages=1),
                  disabled_replay_capacity=dict(page=0,buffer_pages=0),
                  exhausted_retry=dict(page=STRIDE,count=8)).items():
            result[name] = scenario(server, root, name, **options)
    if args.json:
        args.json.write_text(json.dumps(dict(server_sha256=hashlib.sha256(Path(server).read_bytes()).hexdigest(),
                                              cases=result),indent=2)+'\n')
    print('PASS copy data on same-block replay and hidden replacement; terminal failures publish no destination')
