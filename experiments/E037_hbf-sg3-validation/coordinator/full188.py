"""Repeat the 188 GB/s cold workload with two larger full-cube windows."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import gzip
import json
import os
import platform
import re
import resource
import shlex
import subprocess
import sys
import time
import traceback

from pilot import E, HERE, ROOT, LOCK, digest, now, rel, sha

BASE = E / 'results/cold32-001'
RAW = BASE / 'raw'
ENGINE = RAW / 'hbf_detailed_read'


def source():
    run = json.loads((BASE/'run.json').read_bytes())
    assert run['status']=='completed' and sha(ENGINE)==run['source_versions']['binary']
    case, = [x for x in map(json.loads,(RAW/'cases.jsonl').read_bytes().splitlines())
             if x['name']=='cold-188-32']
    old = gzip.decompress((RAW/'cold-188-32.tsv.gz').read_bytes())
    assert digest(old)==case['input_sha256']
    # Each repetition increments just the NAND row/block part of the page number.
    assert sorted(int(x.split()[0]) for x in old.splitlines())==list(range(131072))
    stripe = [int(x.split()[0]) for x in old.splitlines()[:2048]]
    assert sorted(stripe) == list(range(2048))
    return case,old,stripe


def run(raw, size):
    base,old,stripe = source()
    n = size*4096
    trace = ''.join(f'{j+p} 0 64\n' for j in range(0,n,2048) for p in stripe).encode()
    assert trace.startswith(old) and len(trace.splitlines()) == n
    name = f'cold-188-{size}'
    with gzip.open(raw/f'{name}.tsv.gz','xb',compresslevel=2) as file:
        file.write(trace)
    row = dict(name=name,n=n,beats=64,path='cold',argv=base['argv'],input_sha256=digest(trace))
    start = time.monotonic()
    try:
        proc = subprocess.run(['prlimit','--as=2147483648',ENGINE,*row['argv']],input=trace,capture_output=True,timeout=600,
                              env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        row.update(returncode=proc.returncode,stderr=proc.stderr.decode())
        out=proc.stdout
    except subprocess.TimeoutExpired as exc:
        row.update(returncode=124,stderr='600 s timeout')
        out=exc.stdout or b''
    row.update(host_elapsed=time.monotonic()-start,output_sha256=digest(out))
    with gzip.open(raw/f'{name}.jsonl.gz','xb') as file:
        file.write(out)
    return row, out


def main(name):
    assert re.fullmatch('[a-z0-9-]+',name) and Path.cwd()==ROOT
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**31))
    folder = E/'results'/name
    folder.mkdir()
    raw = folder/'raw'
    raw.mkdir()
    meta = dict(run_id=name,experiment_id='E037',created_at=now(),started_at=now(),
        status='running',exit_code=1,working_directory=str(ROOT),
        command=shlex.join([sys.executable,'-B','-S',*sys.argv]),
        config_paths=[rel(HERE/'full188.md'),rel(E/'configs/protocol.md')],
        source_versions=dict(binary=sha(ENGINE),source_run=rel(BASE),script=sha(Path(__file__)),
                             pilot=sha(HERE/'pilot.py'),offers=sha(HERE/'offers.py')),
        dataset=dict(description='16 channels, distinct cold pages, 128/160 MiB per module'),
        environment=dict(cpu=platform.machine(),os=platform.platform(),gpu_ids=[],cpu_threads=2,
                         cpu_lock=LOCK,python=platform.python_version()),
        raw_paths=[],notes='Post hoc full-cube confirmation, no scaling from one module.')
    def save():
        (folder/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    save()
    try:
        with open(LOCK,'a') as lock,ThreadPoolExecutor(max_workers=2) as pool:
            fcntl.flock(lock,fcntl.LOCK_EX)
            meta['lock_at']=now()
            save()
            pairs=list(pool.map(lambda n:run(raw,n), (128,160)))
        (raw/'cases.jsonl').write_text(''.join(json.dumps(r)+'\n' for r,_ in pairs))
        for r, output in pairs:
            assert r['returncode']==0, r
            c,s=map(json.loads,output.splitlines())
            assert c['capacity_bytes']==512*2**30 and c['channels']==16 and c['link_rate']==188
            assert s['requests']==s['senses']==s['commands']==s['decodes']==r['n']
            assert s['cache_hits']==0 and s['core_busy_ps']==32000*r['n']
            assert s['drained'] and s['elapsed_ps']==s['last_response_ps']
            assert s['useful_bytes']==s['beats']*64==r['n']*4096
            print(r['name'],s['useful_bytes']/s['elapsed_ps'],s['useful_bytes']>=3*s['elapsed_ps'])
        meta.update(status='completed',exit_code=0)
    except BaseException:
        meta.update(status='failed',notes=traceback.format_exc())
        raise
    finally:
        meta.update(finished_at=now(), raw_paths=[rel(p) for p in sorted(raw.iterdir())])
        save()


if __name__=='__main__':
    main(sys.argv[1])
