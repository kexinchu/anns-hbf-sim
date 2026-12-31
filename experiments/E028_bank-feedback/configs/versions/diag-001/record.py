"""Execute fresh E028 jobs under a device lease, version inputs and preserve failures."""
from pathlib import Path
import os,json,sys,shutil,fcntl,platform,hashlib,subprocess as sp,shlex,datetime
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def hashes(files):
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    return {str(p):digest(p) for p in files if p.is_file()}
e=Path('experiments/E028_bank-feedback')
job,name=sys.argv[1:3]
gpu=name=='dispatch'
lock=Path('build/laion-ivf/scale/data/30m.gpu.lock' if gpu else '/tmp/anns-e028-sim.lock')
lease=lock.open('a')
fcntl.flock(lease,fcntl.LOCK_EX)
r=e/'results'/job
raw=r/'raw'
record=r/'run.json'
meta=json.loads(record.read_text())
assert meta['status']=='pending' and not list(raw.iterdir())
v=e/'configs/versions'/job
v.mkdir(parents=True)
cfg=e/'configs/grid.json'
files=[cfg,e/'code/record.py',e/'code'/f'{name}.py']
data=[]
if not gpu:
    files.extend([e/'code/clock.cpp',e/'code/bank.hpp'])
    source=Path('experiments/E025_shared-page/results/gpu-001/raw')
    data=[source/f for f in ['old.pages.i32','masks.u8','refs.u16','trace.npz']]+[Path('experiments/E027_bandwidth-accounting/results/replay-001/raw/timeline.npz')]
    for key in sys.argv[3:]:
        d=e/'results'/key
        if d.is_dir():
            assert json.loads((d/'run.json').read_text())['status']=='completed',key
            data+=[d/'run.json']+[p for p in (d/'raw').iterdir() if p.suffix in ('.csv','.json','.u16','.u8','.npy')]
for p in files:shutil.copy2(p,v/p.name)
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
cmd=[sys.executable,'-B',str(v/f'{name}.py'),str(raw),*sys.argv[3:]]
info=dict(os=platform.platform(),python=sys.version,lock=str(lock),threads=1 if gpu else 2,compiler=sp.getoutput('g++ --version').splitlines()[0])
if gpu: info['device']=sp.getoutput('nvidia-smi --query-gpu=name,memory.used,driver_version --format=csv')
meta.update(started_at=stamp(),status='running',working_directory=os.getcwd(),environment=info,
  command=shlex.join(['.venv/bin/python','-B',*sys.argv]),config_paths=[str(cfg)],dataset=dict(name='synthetic completion queue' if gpu else 'LAION 30M E025 + E027 p35',sha256=hashes(data)),
  source_versions=dict(git=sp.getoutput('git rev-parse HEAD'),sha256=hashes(files+list(v.iterdir()))),
  notes='Source graph30/env.sh for CUDA. Synthetic scheduling only.' if gpu else 'H200 and HBF are simulated. Costs and raw counts in output CSV.')
def save():record.write_text(json.dumps(meta,indent=2)+'\n')
save()
with (raw/'stdout.log').open('x') as out:
    ret=sp.call(cmd,env=env,stdout=out,stderr=sp.STDOUT)
h=hashes(sorted(raw.rglob('*')))
meta.update(finished_at=stamp(),status='failed' if ret else 'completed',exit_code=ret,raw_paths=list(h),raw_sha256=h)
save()
print((raw/'stdout.log').read_text()[-2000:])
sys.exit(ret)
