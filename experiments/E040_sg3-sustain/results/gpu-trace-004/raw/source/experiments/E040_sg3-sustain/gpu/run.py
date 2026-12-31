"""Record an immutable T145 run with the lease held through CUDA teardown."""
import argparse, datetime, fcntl, hashlib, json, os, platform, re, shlex, shutil, subprocess, sys
from pathlib import Path

A=Path(__file__).resolve().parent
E=A.parent
ROOT=E.parents[1]
OLD=E.parent/'E039_gpu-ftl-sg3'
LOCK=ROOT/'build/laion-ivf/scale/data/30m.gpu.lock'

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def rel(p):
    return str(p.relative_to(ROOT))

def nvidia(arg):
    return subprocess.check_output(['nvidia-smi',arg,'--format=csv,noheader'],text=True).strip()

def main(rid,*extra):
    if not re.fullmatch('gpu-[a-z0-9-]+',rid):raise ValueError(rid)
    run=E/'results'/rid
    run.mkdir()
    raw=run/'raw';raw.mkdir()
    pressure=tuple(extra)==('pressure',)
    program='pressure.py' if pressure else 'trace.py' if extra else 'bench.py'
    command=[sys.executable,'-B',rel(A/program),rel(raw),*(() if pressure else extra)]
    m=dict(run_id=rid,experiment_id='E040',status='pending',created_at=now(),
           command=shlex.join([sys.executable,'-B',rel(A/'run.py'),rid,*extra]),working_directory=str(ROOT),
           environment=dict(lock=rel(LOCK),os=platform.platform(),python=platform.python_version(),
              cuda_setup='experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh'),
           dataset=dict(name='E039 LAION stable SQ and ACK',passes=2,pages_per_pass=11559448,
                        run_sha256=sha(OLD/'results/stable-001/run.json'),gpu_sha256=sha(OLD/'gpu/stable-001/summary.json')),
           source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256={}),
           config_paths=[rel(A/'plan.md')],raw_paths=[],exit_code=1)
    if pressure:
        m['config_paths'].append(rel(A/'pressure-plan.md'))
        m['dataset'].update(score_group=2,queue_batch=2,passes=1)
    elif extra:
        m['config_paths'].append(rel(A/'trace-plan.md'))
        m['dataset'].update(trace=extra[0],cases=list(extra[1:]))
    def save():
        f=run/'run.tmp';f.write_text(json.dumps(m,indent=2)+'\n');f.replace(run/'run.json')
    save()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with LOCK.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        m.update(status='running',started_at=now());save()
        try:
            m['environment'].update(gpu=nvidia('--query-gpu=name,uuid,driver_version,memory.total,memory.used,temperature.gpu,utilization.gpu,clocks.sm,clocks.mem'),
                processes=nvidia('--query-compute-apps=pid,used_memory'),threads=1)
            if m['environment']['processes']:raise RuntimeError('GPU occupied')
            files=[*A.glob('*.py'),*A.glob('*plan.md'),ROOT/'src/gpu_ftl.hpp',ROOT/'tests/gpu_maintenance.cpp',*ROOT.glob('src/gpu_maintenance*')]
            if pressure:files.extend([OLD/'code/score.cu',OLD/'gpu/device.py',ROOT/'src/gpu_ftl.cu'])
            for p in sorted(files):
                dest=raw/'source'/rel(p);dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(p,dest);m['source_versions']['sha256'][rel(p)]=sha(dest)
            save()
            with (raw/'console.log').open('x') as log:
                checks=['g++','-std=c++17','-Wall','-Wextra','-Werror','-pedantic','-Isrc','tests/gpu_maintenance.cpp','-o',str(raw/'test')]
                for cmd in [checks,[str(raw/'test')],command]:
                    print(shlex.join(cmd),file=log,flush=True)
                    r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=600)
                    m['exit_code']=r.returncode;r.check_returncode()
            assert all(sha(ROOT/k)==v for k,v in m['source_versions']['sha256'].items())
            m.update(status='completed',exit_code=0)
        except BaseException as e:
            m.update(status='failed',notes=repr(e),exit_code=m['exit_code'] or 1)
            raise
        finally:
            files=sorted(p for p in raw.rglob('*') if p.is_file())
            m.update(finished_at=now(),raw_paths=[rel(p) for p in files if p.stat().st_size],
                     raw_sha256={rel(p):sha(p) for p in files});save()

if __name__=='__main__':main(*sys.argv[1:])
