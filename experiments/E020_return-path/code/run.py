"""Registered CPU replay or GPU measurement. All paths relative to repository root."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,platform,subprocess,sys,shlex,traceback
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def smi():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free,clocks.sm,clocks.mem,temperature.gpu','--format=csv'],text=True).strip()
e=Path('experiments/E020_return-path')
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
inputs=[old/'results'/x/'raw/trace.npz' for x in ('gpu-001',)]
env=dict(host=platform.platform(),python=sys.version,lock='build/laion-ivf/scale/data/30m.gpu.lock' if gpu else '/tmp/anns-hbf-e020-cpu.lock')
cmd=[sys.executable,'-B',str(e/'code'/(mode+'.py')),str(raw),*sys.argv[3:]]
files+=[Path(cmd[2])]

stream=e.parent/'E018_streaming-slots'
inputs += [old/'results'/x/'raw/pages.i32' for x in ('gpu-001',)]
inputs += [payload/k for k in ['staged/p35.npz','directory.npz','posting_ids.i32','heads.npy']]
inputs += [Path('build/laion-ivf/scale/data/30m.gt.npy'),stream/'results/sim-001/raw/pieces.npz',prev/'results/ticks-001/raw/projections.npz',stream/'analysis/paired.csv']
last=e.parent/'E019_continuous-feed'
inputs+=[last/'results/refs-001/run.json',last/'results/refs-001/raw/summary.json',last/'results/factor-001/raw/grid.csv',prev/'results/ticks-001/raw/fit.csv']
files+=[last/'code/exact.py',last/'code/engine.cpp',last/'code/controller.hpp',last/'code/sweep.py',e.parent/'E013_selective-return/code/select.cu']
files += [stream/'code/work.py',stream/'code/cost.py',old/'code/media.cpp']
files += [x for x in (e/'code').iterdir() if x.is_file()]
env['compiler']=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]
for x in sys.argv[3:]:
    r=e/'results'/x/'run.json'
    if r.exists():
        assert json.loads(r.read_text())['status']=='completed'
        inputs.append(r)
if gpu:
    files+=[base/'graph30/env.sh',old/'code/bench.py',old/'code/append.cu',old/'configs/grid.json',
        base/'spann30_query.py',base/'spann30_query.cu',e.parent/'E008_gpu-single-copy/code/layout.cu',
        e.parent/'E011_gpu-delivery/code/transport.cu',stream/'code/stream.cu']
    st=(payload/'posting.f16.img').stat()
    env['fixture']=[str(payload/'posting.f16.img'),st.st_size,st.st_mtime_ns]
    inputs+=[Path('build/laion-ivf/graph-v1/query.npy'),old/'results/gpu-001/run.json']
    env['gpu_start']=smi()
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
