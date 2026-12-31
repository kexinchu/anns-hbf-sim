"""E033 CPU-only reservation, source snapshots and immutable run files."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,platform,shlex,shutil,subprocess as sp,sys
e=Path('experiments/E033_spann-refresh')
cfg=e/'configs/grid.json'
lease=Path(json.loads(cfg.read_text())['cpu_lock']).open('a')
fcntl.flock(lease,fcntl.LOCK_EX)
rid,stage=sys.argv[1:3]
v=e/'configs/versions'/rid
r=e/'results'/rid;raw=r/'raw';receipt=r/'run.json'
m=json.loads(receipt.read_text())
assert m['status']=='pending' and not list(raw.iterdir())
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hashes(paths):return {str(p):sha(p) for p in paths}
def save():receipt.write_text(json.dumps(m,indent=2)+'\n')
v.mkdir(parents=True,exist_ok=False)
src=[cfg,*sorted((e/'code').glob('*.*'))]
for p in src:shutil.copy2(p,v/p.name)
arch={Path('experiments/E025_shared-page/results/gpu-001'):['old.pages.i32','refs.u16','masks.u8','trace.npz'],
      Path('experiments/E031_spann-segment-submit/results/replay-confirm-001'):['gates.csv','timeline.npz']}
inputs={}
for d,names in arch.items():
    ref=json.loads((d/'run.json').read_text());assert ref['status']=='completed'
    inputs.update(hashes([d/'run.json']))
    for n in names:
        p=d/'raw'/n;digest=sha(p)
        assert digest==ref['raw_sha256'][str(p)],p
        inputs[str(p)]=digest
inputs.update(hashes([Path('build/tier30/spann/staged/p35.npz'),Path('build/laion-ivf/scale/data/30m.gt.npy')]))
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
m.update(status='running',started_at=stamp(),working_directory=str(Path.cwd()),command=shlex.join(['.venv/bin/python','-B',*sys.argv]),
   environment=dict(os=platform.platform(),python=sys.version,threads=2,cpu_lock=lease.name,compiler=sp.getoutput('g++ --version').splitlines()[0]),
   dataset=dict(name='LAION 30M E025 p35 E031 early-262144',sha256=inputs),
   source_versions=dict(git=sp.getoutput('git rev-parse HEAD'),sha256=hashes([*src,*sorted(v.iterdir())])),
   config_paths=[str(cfg)],notes='CPU replay only. Individual physical sense counters, same-die exclusion. No lifetime model.')
save()
with (raw/'run.log').open('x') as log:
    rc=sp.call([sys.executable,'-B',str(v/'run.py'),str(raw),stage],env=env,stdout=log,stderr=sp.STDOUT)
dig=hashes(sorted(raw.glob('*')))
m.update(status='failed' if rc else 'completed',finished_at=stamp(),exit_code=rc,raw_paths=list(dig),raw_sha256=dig)
save();print((raw/'run.log').read_text()[-1200:]);sys.exit(rc)
