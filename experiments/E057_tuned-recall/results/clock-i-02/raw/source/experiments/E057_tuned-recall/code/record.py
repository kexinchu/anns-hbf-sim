"""One immutable local invocation. Record failures as well as successful runs."""
import datetime, fcntl, hashlib, json, os, platform, re, shlex, shutil, subprocess, sys
from pathlib import Path

E=Path(__file__).resolve().parents[1]
ROOT=E.parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def rel(p):return str(p.relative_to(ROOT))

def main():
    rid,resource,*args=sys.argv[1:]
    assert re.fullmatch('[a-z0-9-]+',rid) and resource in ('gpu','cpu','check','ivf','lists','cagra','bang','replay1','replay2','replay3','replay4','replay5','replay6','replay7','replay8','replay9','replay10','replay11','replay12','replay13','replay14')
    lockpath={'gpu':ROOT/'build/laion-ivf/scale/data/30m.gpu.lock','cpu':Path('/tmp/anns-hbf-e031-cpu.lock'),'check':Path('/tmp/anns-hbf-e047-check.lock')}.get(resource,Path('/tmp/anns-hbf-e057-'+resource+'.lock'))
    run=E/'results'/rid
    run.mkdir()
    raw=run/'raw';raw.mkdir()
    def save():
        tmp=run/'run.tmp'
        tmp.write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n')
        tmp.replace(run/'run.json')
    env=dict(os.environ,OMP_NUM_THREADS='2' if resource=='cagra' else '1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    m=dict(run_id=rid,experiment_id='E057',status='pending',created_at=now(),command=shlex.join([sys.executable,'-B',*sys.argv]),working_directory=str(ROOT),exit_code=1,environment=dict(resource=resource,lock=str(lockpath),platform=platform.platform(),python=platform.python_version(),cpu_threads=2 if resource in ('ivf','lists','cagra','cpu','bang') else 1),dataset=dict(name='LAION 30M fixed eligible 1024, L0 variable B W1 H200 SG3',queries=1024,truth_sha256=sha(ROOT/'build/laion-ivf/scale/data/30m.gt.npy'),query_sha256=sha(ROOT/'build/laion-ivf/graph-v1/query.npy'),preprocessing='FP16 corpus, squared L2, queries against truth rows 256:1280'),source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256={}),config_paths=[rel(E/'configs/protocol.md'),rel(E/'configs/interface.md')],raw_paths=[])
    m['environment'].update(cpu=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),load=os.getloadavg(),library_path=env.get('LD_LIBRARY_PATH',''),threads=env['OMP_NUM_THREADS'])
    save()
    with lockpath.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        m.update(status='running',started_at=now(),notes='Local locked lane. Timings are virtual device times except explicit GPU kernel calibration.')
        save()
        try:
            if resource=='gpu':
                def probe(*args):return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader'],text=True).strip()
                m['environment'].update(gpu=probe('--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,utilization.gpu'),processes=probe('--query-compute-apps=pid,used_memory'))
                if m['environment']['processes']:raise RuntimeError('GPU occupied')
            files=[p for p in [*E.joinpath('code').glob('*'),*E.joinpath('gpu').glob('*'),*ROOT.joinpath('src').glob('gpu_ftl*'),*ROOT.joinpath('src').glob('sg3*'),ROOT/'src/anns_sg3_replay.cpp',ROOT/'src/hbf_detailed_read.cpp',ROOT/'src/rolling_page_server.cpp',E/'configs/protocol.md',E/'configs/interface.md',E/'configs/cagra.md',ROOT/'CMakeLists.txt'] if p.is_file()]
            src=raw/'source';src.mkdir()
            for p in files:
                dest=src/rel(p);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
                m["source_versions"]["sha256"][rel(p)]=sha(dest)
                assert sha(p)==sha(dest)
            save()
            with (raw/'console.log').open('x') as log:
                cmd=[a.replace('{raw}',str(raw)) for a in args]+[str(raw)]
                r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                m.update(exit_code=r.returncode,status='failed' if r.returncode else 'completed')
            if r.returncode:
                m['notes']='Invocation failed, see raw/console.log. Keep the raw files and use a fresh run ID for the next attempt.'
                raise SystemExit(r.returncode)
            for arg in cmd:
                path=Path(arg).resolve()
                if path.is_relative_to(ROOT) and rel(path) in m['source_versions']['sha256']:
                    assert sha(path)==m['source_versions']['sha256'][rel(path)]
        except Exception as ex:
            m.update(status='failed',notes=repr(ex));raise
        finally:
            files=sorted(p for p in raw.rglob('*') if p.is_file())
            m.update(finished_at=now(),raw_paths=[rel(p) for p in files if p.stat().st_size],raw_sha256={rel(p):sha(p) for p in files})
            save()
if __name__=='__main__':main()
