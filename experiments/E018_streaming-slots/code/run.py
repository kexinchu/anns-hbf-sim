"""Registered CPU replay or GPU measurement. All paths relative to repository root."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,platform,subprocess,sys,shlex,traceback
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def smi():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free,clocks.sm,clocks.mem,temperature.gpu','--format=csv'],text=True).strip()
e=Path('experiments/E018_streaming-slots')
old=e.parent/'E016_batch-flow'
prev=e.parent/'E017_accelerator-scaling'
payload=Path('build/tier30/spann')
base=e.parent/'laion-ivf-rabitq/tier-frontier'
rid,mode=sys.argv[1:3]
raw=e/'results'/rid/'raw'
record=raw.parent/'run.json'
info=json.loads(record.read_text())
assert info['status']=='pending' and not any(raw.iterdir())
gpu=mode.startswith('gpu')
cfg=e/'configs/grid.json'
files=[cfg,e/'code/run.py',e/'code/reserve.sh',prev/'configs/model.json']
inputs=[old/'results'/x/'raw/trace.npz' for x in ('gpu-001','edge-001')]
env=dict(host=platform.platform(),python=sys.version,lock='build/laion-ivf/scale/data/30m.gpu.lock' if gpu else None)
cmd=[sys.executable,'-B',str(e/'code'/(mode+'.py')),str(raw),*sys.argv[3:]]
files+=[Path(cmd[2])]
if gpu or mode=='work':
    inputs+=[payload/k for k in ['staged/p35.npz','directory.npz','posting_ids.i32','heads.npy']]
    inputs+=[Path('build/laion-ivf/scale/data/30m.gt.npy'),Path('build/laion-ivf/graph-v1/query.npy'),
        e.parent/'E004_single-copy-layout/results/layout-001/raw/input-sha256.json']
if gpu:
    files+=[e/'code/stream.cu',old/'code/bench.py',old/'code/append.cu',old/'configs/grid.json',
        base/'spann30_query.py',base/'spann30_query.cu',base/'graph30/env.sh',e.parent/'E008_gpu-single-copy/code/layout.cu',
        e.parent/'E011_gpu-delivery/code/transport.cu']
    inputs+=[old/'results/gpu-001/run.json']
    env['gpu_start']=smi()
    st=(payload/'posting.f16.img').stat()
    env['fixture']=[str(payload/'posting.f16.img'),st.st_size,st.st_mtime_ns]
elif mode in ('work','slabs'):
    inputs += [old/'results'/x/'raw/pages.i32' for x in ('gpu-001','edge-001')]
    files += [old/'code/media.cpp',prev/'code/landing.py',prev/'code/media_cache.py',prev/'code/scale.py',prev/'code/calibrate.py']
elif mode.startswith('sim'):
    files += [e/'code'/x for x in ('slabs.py','work.py','scheduler.py','cost.py')]
    inputs += [prev/'results/ticks-001/raw/projections.npz',prev/'analysis/primary.csv',prev/'results/ticks-001/raw/fit.csv']
    for x in sys.argv[3:]:inputs+=list((e/'results'/x/'raw').glob('*'))
else:raise ValueError(mode)
manifest=lambda paths:{str(p):sha(p) for p in paths if p.is_file()}
info.update(status='running',started_at=now(),working_directory=str(Path.cwd()),command='bash '+str(e/'code/reserve.sh')+' '+shlex.join(sys.argv[1:]),
    environment=env,source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256=manifest(files)),
    config_paths=[str(cfg),str(prev/'configs/model.json')],dataset=dict(name='E016 LAION 30M SPANN p35 1024 paired queries',sha256=manifest(inputs)),
    notes='Input provenance in E016 gpu-001 and edge-001. H200+HBF is simulated. Child command '+shlex.join(cmd))
record.write_text(json.dumps(info,indent=2)+'\n')
with (raw/'stdout.log').open('x') as log:
    try:rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
    except Exception:traceback.print_exc(file=log);rc=1
if gpu:env.update(gpu_end=smi())
dig=manifest(sorted(raw.iterdir()))
info.update(status='completed' if not rc else 'failed',finished_at=now(),exit_code=rc,raw_paths=list(dig),raw_sha256=dig)
record.write_text(json.dumps(info,indent=2)+'\n')
print((raw/'stdout.log').read_text()[-850:])
sys.exit(rc)
