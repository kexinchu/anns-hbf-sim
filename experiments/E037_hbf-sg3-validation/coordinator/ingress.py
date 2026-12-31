"""Control the external offer rate on both sides, preserving binaries and the five address sequences."""
import fcntl
import gzip
import json
import os
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import traceback
from offers import HERE, PLAN, samples, frozen
from pilot import E, ROOT, LOCK, check, wire, rel, sha, now

BASE = E/'results/ecc-control-001'


def traces():
    assert frozen() == json.loads((HERE/'frozen.json').read_bytes())
    for name,rows in samples():
        if name.startswith('burst-'):
            assert len(rows)==512 and all(r[2]==0 for r in rows)
            yield name, [(p,b,2*i) for i,(p,b,_) in enumerate(rows)]


def run(name):
    assert Path.cwd()==ROOT and re.fullmatch('[a-z0-9-]+',name)
    ref=json.loads((BASE/'run.json').read_bytes())
    assert ref['status']=='completed'
    commands={k:ref['source_versions'][k] for k in ('flashlab','detailed')}
    assert sha(Path(commands['flashlab']['argv'][2]))==PLAN['config_sha256']
    for cmd in commands.values():
        assert sha(Path(cmd['argv'][0]))==cmd['binary']
    out=E/'results'/name
    out.mkdir()
    raw=out/'raw'
    raw.mkdir()
    meta=dict(run_id=name,experiment_id='E037',status='running',created_at=now(),started_at=now(),
        working_directory=str(ROOT),command=shlex.join([sys.executable,'-B','-S',*sys.argv]),
        source_versions=dict(**commands,checks={x:sha(HERE/x) for x in ('ingress.py','offers.py','pilot.py')}),
        config_paths=[rel(HERE/x) for x in ('pilot.json','frozen.json','ingress.md')],
        raw_paths=[],exit_code=1,environment=dict(os=platform.platform(),threads=1,cpu_lock=LOCK,gpu_ids=[]),
        dataset=dict(base='ecc-control-001',case='burst',pages=512,arrival_ns=2),
        notes='Post hoc only. Same cold page order. Independent offers at two-nanosecond intervals.')
    def save():
        (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    save()
    try:
        with open(LOCK,'a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for label,rows in traces():
                for target,cmd in commands.items():
                    inp=wire(rows,target)
                    with tempfile.TemporaryDirectory() as tmp:
                        p=subprocess.run(cmd['argv'],input=inp,capture_output=True,timeout=90,
                                         cwd=tmp,env=dict(os.environ,OMP_NUM_THREADS='1'))
                    for k,content in [('input',inp),('jsonl',p.stdout),('stderr',p.stderr)]:
                        with (raw/f'{target}-{label}.{k}.gz').open('xb') as fp:
                            fp.write(gzip.compress(content,compresslevel=2,mtime=0))
                    assert p.returncode==0,p.stderr[-500:]
                    check(p.stdout,target,rows)
        meta.update(status='completed',exit_code=0)
    except BaseException:
        meta.update(status='failed',notes=traceback.format_exc())
        raise
    finally:
        meta.update(finished_at=now(),raw_paths=[rel(p) for p in sorted(raw.iterdir())],
                    raw_sha256={rel(p):sha(p) for p in sorted(raw.iterdir())})
        save()


def report(name):
    folder=E/'results'/name
    meta=json.loads((folder/'run.json').read_bytes())
    assert meta['status']=='completed'
    results={}
    for label,rows in traces():
        r={}
        for target in ('flashlab','detailed'):
            for k in ('input','jsonl'):
                path=folder/'raw'/f'{target}-{label}.{k}.gz'
                assert meta['raw_sha256'][rel(path)]==sha(path)
                data=gzip.decompress(path.read_bytes())
                if k=='input':
                    assert data==wire(rows,target)
            times=check(data,target,rows)
            r[target+'_GBps']=len(rows)*4096/max(times.values())
            r[target+'_P50_ns']=statistics.median(times[i+1]-x[2] for i,x in enumerate(rows))
            if target=='flashlab':
                work=json.loads(data.splitlines()[1])['device_delta']['hbf']['stage_work']
                r['ingress_ns']=work['ingress_queue_wait_work_ns']/len(rows)
                r['scheduler_ns']=work['scheduler_queue_wait_work_ns']/len(rows)
        for field in ('GBps','P50_ns'):
            r[field+'_pct']=100*(r['detailed_'+field]/r['flashlab_'+field]-1)
        results[label]=r
    assert len(results)==5
    print(json.dumps(dict(by_case=results,median={k:statistics.median(r[k] for r in results.values())
                                               for k in next(iter(results.values()))}),indent=2))


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[2]=='--run':
        run(sys.argv[1])
    report(sys.argv[1])
