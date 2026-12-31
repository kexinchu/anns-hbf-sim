"""Paired physical page controls with separately timed external offers. CPU only."""
import argparse
import datetime
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import tempfile
import traceback

from offers import HERE, PLAN as P, digest, frozen, samples

E = HERE.parent
ROOT = E.parents[1]
LOCK = "/tmp/anns-hbf-e031-cpu.lock"
DONOR = ROOT / 'build/hbf-ftl-audit/external-reference' / ('HBFSim-' + P['flashlab'])
BIN = DONOR / 'build/hbfsim'
CFG = DONOR / 'configs/systems/4hbm-4hbf.cfg'


def rel(path):
    return str(path.relative_to(ROOT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def flash_cmd():
    options = {'system-config': CFG, 'enable-hbm': 'true', 'enable-hbf': 'true',
               'enable-external': 'false', 'static-hbf-blocks-per-plane': 1,
               'hbf-wear-output-prefix': 'wear', 'hbf-stacks': 1,
               'hbf-channels': P['channels'], 'hbf-dies-per-channel': P['dies'],
               'hbf-planes-per-die': P['banks'], 'hbf-pages-per-block': P['rows'],
               'hbf-blocks-per-plane': P['blocks'], 'hbf-speed-grade': 3,
               'hbf-read-ns': P['tr_ns'], 'hbf-gc-low-watermark-pages': 0,
               'hbf-thermal-enable': 'false', 'hbf-channel-bw': P['core']}
    return [str(BIN)] + [q for k, v in options.items() for q in ('--'+k, str(v))]


def event_cmd(binary):
    options = {'channels': P['channels'], 'dies': P['dies'], 'banks': P['banks'],
               'blocks': P['blocks'], 'cores': 1, 'core-bytes-ns': P['core'],
               'tr-ps': P['tr_ns']*1000, 'mode': 'burst', 'burst-cap': 1, 'timed': 1,
               'mocs-supported': 4096, 'mocs': 4096, 'link-rate': P['link'],
               'require-32g': 1, 'qd': P['pages']}
    return [str(binary)] + [q for k, v in options.items() for q in ('--'+k, str(v))]


def wire(rows, target):
    if target == 'detailed':
        return ''.join(f'{page} 0 64 {ns*1000}\n' for page, _, ns in rows).encode()
    body = ''.join(f'TX id=r{i+1} target=HBF_PHYSICAL op=R addr={address} bytes=4096 '
                   f'issue_ns={ns} duration_ns=0 deps=- stack=-\n'
                   for i, (_, address, ns) in enumerate(rows))
    uid = digest(json.dumps(rows).encode())
    return f'BEGIN e037 {uid} {digest(body.encode())}\n{body}END e037\nQUIT\n'.encode()


def check(data, target, rows):
    lines = [json.loads(x) for x in data.splitlines()]
    n = len(rows)
    if target == 'detailed':
        assert lines[0]['kind'] == 'config'
        end = lines[-1]
        assert end['kind'] == 'summary' and end['drained'] == 1
        assert end['senses'] == end['requests'] == end['commands'] == n
        assert end['useful_bytes'] == 4096*n and end['cache_hits'] == 0
        assert sum(r['kind']=='core' for r in lines) == n
        submits = [r for r in lines if r['kind']=='submit']
        assert [(r['page'], r['not_before_ps']) for r in submits] == [(pg, ns*1000) for pg,_,ns in rows]
        done = {r['id']:r['at_ps']/1000 for r in lines if r['kind']=='complete'}
    else:
        (batch,) = [r for r in lines if 'transaction_completions' in r]
        assert batch['transactions'] == n and batch['transaction_bytes'] == n*4096
        media = batch['device_delta']['hbf']
        assert media['page_reads'] == n and media['physical_read_bytes'] == n*4096
        assert media['mapping_lookup_ops'] == 0
        done = {}
        for r in batch['transaction_completions']:
            i = int(r['id'][1:])
            assert i not in done and r['arrival_ns'] == rows[i-1][2]
            assert r['logical_bytes'] == r['physical_bytes'] == 4096
            done[i] = r['finish_ns']
    assert set(done) == set(range(1,n+1))
    assert all(done[i]>rows[i-1][2] for i in done)
    return done


def run(args):
    assert re.fullmatch(r'[A-Za-z0-9_-]+', args.run)
    assert Path.cwd() == ROOT
    for line in (HERE/'freeze.sha256').read_text().splitlines():
        h, name = line.split()
        assert sha(HERE/name) == h
    assert frozen() == json.loads((HERE/'frozen.json').read_text())
    cmd = flash_cmd() if args.target == 'flashlab' else event_cmd(args.binary.resolve())
    engine = Path(cmd[0])
    if args.target == 'flashlab':
        assert sha(BIN) == P['binary_sha256'] and sha(CFG) == P['config_sha256']
    out = E/'results'/args.run
    out.mkdir()
    raw = out/'raw'
    raw.mkdir()
    versioned = [Path(__file__).resolve(), HERE/'offers.py', HERE/'pilot.json', HERE/'frozen.json']
    if args.target=='detailed':
        versioned += [ROOT/'src/hbf_detailed_read.cpp',ROOT/'scripts/prepare_eventlab.py',
                      *sorted((ROOT/'scripts').glob('*_overlay.py'))]
    meta = dict(experiment_id='E037', run_id=args.run, created_at=now(), status='running',
                command=shlex.join([sys.executable,'-B', '-S', *sys.argv]), engine_command=cmd,
                working_directory=str(ROOT), source_versions=dict(git=subprocess.check_output(
                    ['git','rev-parse','HEAD'],text=True).strip(), binary=sha(engine),
                    files={rel(f):sha(f) for f in versioned},
                    donor=P['flashlab'] if args.target=='flashlab' else 'EventLab project overlay'),
                environment=dict(os=platform.platform(), cpu=platform.machine(), python=platform.python_version(),
                    lock=LOCK, threads=1, gpu_ids=[]), dataset=dict(offers=sha(HERE/'frozen.json'),
                    source='Synthetic, 512 unique physical pages per case. Fixed before either run.'),
                config_paths=[rel(HERE/q) for q in ['pilot.json','design.md','frozen.json','freeze.sha256']],
                raw_paths=[], started_at=now(), exit_code=1, notes='Unfitted open arrivals. No GPU.')
    def log():
        (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    log()
    try:
        for label, rows in samples():
            data = wire(rows,args.target)
            with tempfile.TemporaryDirectory() as tmp, open(LOCK, 'a') as resource:
                fcntl.flock(resource, fcntl.LOCK_EX)
                assert sha(engine) == meta['source_versions']['binary']
                child = subprocess.run(cmd, input=data, cwd=tmp, capture_output=True,
                                       timeout=90, env=dict(os.environ, OMP_NUM_THREADS='1'))
            for suffix, buf in [('input',data),('jsonl',child.stdout),('stderr',child.stderr)]:
                if not buf and suffix=='stderr':
                    continue
                p = raw/f'{label}.{suffix}.gz'
                with p.open('xb') as fp:
                    fp.write(gzip.compress(buf, compresslevel=2, mtime=0))
                meta['raw_paths'].append(rel(p))
            if child.returncode:
                raise ValueError(f'{label} exited {child.returncode}: {child.stderr[-600:]}')
            check(child.stdout,args.target,rows)
            print(label, 'verified', flush=True)
        meta.update(status='completed', exit_code=0)
    except Exception:
        meta.update(status='failed', notes=traceback.format_exc())
        raise
    finally:
        meta.update(finished_at=now(), raw_sha256={r:sha(ROOT/r) for r in meta['raw_paths']})
        log()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('target', choices=['flashlab','detailed'])
    parser.add_argument('--binary', type=Path, default=ROOT/'build-e037-a/hbf_detailed_read')
    run(parser.parse_args())
