"""Freeze E037 cube input bytes and vary only the sense latency. No new clock."""
import fcntl
import gzip
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import traceback

from pilot import E, HERE, LOCK, ROOT, now, rel, sha
from offers import digest

SOURCE = E/'results/cube-001'
RAW = SOURCE/'raw'
TR = (3, 4, 20)


def load_base():
    base = {c['name']:c for c in map(json.loads,(RAW/'cases.jsonl').read_text().splitlines())}
    for i in (1,2):
        name = f'cold-192-{i}'
        c = base[name]
        assert c['returncode']==0 and c['n']==i*4096 and c['beats']==64
        assert c['argv'][c['argv'].index('--tr-ps')+1]=='2000000'
        data = gzip.decompress((RAW/f'{name}.tsv.gz').read_bytes())
        assert digest(data)==c['input_sha256']
        yield i, data, c['argv']


def main(name):
    assert re.fullmatch('[a-z0-9-]+',name) and Path.cwd()==ROOT
    base = json.loads((SOURCE/'run.json').read_text())
    engine = RAW/'hbf_detailed_read'
    assert base['source_versions']['binary']==sha(engine)
    out = E/'results'/name
    out.mkdir()
    raw = out/'raw'
    raw.mkdir()
    m = dict(run_id=name, experiment_id=E.name.split('_')[0], created_at=now(),
             started_at=now(), command=shlex.join([sys.executable,'-B','-S',*sys.argv]),
             working_directory=str(ROOT), status='running', notes='Post hoc tR control; immutable paired inputs.',
             source_versions=dict(binary=sha(engine), baseline=rel(SOURCE), script=sha(Path(__file__)),
                                  pilot=sha(HERE/'pilot.py'), offers=sha(HERE/'offers.py')),
             dataset=dict(source=rel(RAW), label='same cold-192 inputs (1 and 2 MiB per module)'),
             config_paths=[rel(HERE/'slow.md'),rel(E/'configs/protocol.md')],
             environment=dict(cpu=platform.machine(),os=platform.platform(),python=platform.python_version(),
                              gpu_ids=[],cpu_threads=1,cpu_lock=LOCK),raw_paths=[],exit_code=1)
    def record():
        (out/'run.json').write_text(json.dumps(m,indent=2)+'\n')
    record()
    try:
        cases = {}
        for us in TR:
            for size,data,argv in load_base():
                args = argv.copy()
                args[args.index('--tr-ps')+1]=str(us*10**6)
                label=f'tr{us}-{size}'
                with open(LOCK,'a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    proc=subprocess.run([engine,*args],input=data,capture_output=True,
                                        timeout=240,env=dict(os.environ,OMP_NUM_THREADS='1'))
                p=raw/(label+'.jsonl')
                with p.open('xb') as fp:
                    fp.write(proc.stdout)
                m['raw_paths'].append(rel(p))
                cases[label]=dict(argv=args,input_sha256=digest(data),sha256=sha(p),
                                  returncode=proc.returncode,stderr=proc.stderr.decode())
                assert proc.returncode==0, cases[label]
                cfg,s=map(json.loads,proc.stdout.splitlines())
                assert cfg['tr_ps']==us*10**6 and cfg['capacity_bytes']==512*2**30
                assert s['senses']==s['commands']==s['requests']==size*4096
                assert s['drained'] and s['cache_hits']==0 and s['peak_sensing']<=2048
                assert s['useful_bytes']==s['beats']*64==size*16*2**20
                assert s['elapsed_ps']==s['last_response_ps']
                assert s['senses']*cfg['tr_ps']<=2048*s['elapsed_ps']
                print(label,s['useful_bytes']/s['elapsed_ps'],flush=True)
        m.update(status='completed',exit_code=0)
    except BaseException:
        m.update(status='failed',notes=traceback.format_exc())
        raise
    finally:
        p=raw/'cases.json'
        with p.open('x') as stream:
            json.dump(cases,stream,indent=2)
        m['raw_paths'].append(rel(p))
        m.update(finished_at=now())
        record()


if __name__=='__main__':
    main(sys.argv[1])
