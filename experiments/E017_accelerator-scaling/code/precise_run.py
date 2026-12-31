"""Run only freshly reserved measurements. All artefacts live under raw/."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,platform,subprocess,sys,shlex,traceback
def now(): return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def smi():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.memory,temperature.gpu','--format=csv'],text=True).strip()
e=Path('experiments/E017_accelerator-scaling')
old=e.parent/'E016_batch-flow'
cfg=e/'configs/model.json'
rid,mode=sys.argv[1:3]
rr=e/'results'/rid
raw=rr/'raw'
record=rr/'run.json'
info=json.loads(record.read_text())
assert info['status']=='pending' and not any(raw.iterdir())
gpu=mode in ('probe','profile')
base=e.parent/'laion-ivf-rabitq/tier-frontier'
files=[cfg,e/'code/precise_run.py',e/'code/precise.sh']
inputs=[old/'results'/id/'raw/trace.npz' for id in ('gpu-001','edge-001')]
env=dict(host=platform.platform(),python=sys.version,lock='build/laion-ivf/scale/data/30m.gpu.lock' if gpu else None)
cmd=[sys.executable,'-B']
if gpu:
    files += [e/'code/device.py',e/'code/throughput.cu',old/'code/bench.py',old/'code/append.cu',old/'configs/grid.json',
        base/'spann30_query.py',base/'spann30_query.cu',base/'graph30/env.sh',e.parent/'E008_gpu-single-copy/code/layout.cu',
        e.parent/'E011_gpu-delivery/code/transport.cu',e/'code/instrument.py',e/'code/marked.py']
    inputs+=[Path('build/tier30/spann/staged/p35.npz'),Path('build/laion-ivf/scale/data/30m.gt.npy'),old/'results/gpu-001/run.json']
    nsys='build/laion-ivf/tools/nsight/opt/nvidia/nsight-systems/2026.5.2/bin/nsys'
    env.update(gpu_start=smi(),profiling_tool=subprocess.check_output([nsys,'--version'],text=True).strip())
    cmd+=[str(e/'code/device.py'),str(raw),mode]
    cmd=[nsys,'profile','--sample=none','--cpuctxsw=none','--trace=cuda,nvtx','--cuda-graph-trace=node','--export=sqlite','--stats=false','-o',str(raw/'gpu'),*cmd]
elif mode=='cache':
    files+=[e/'code/media_cache.py',old/'code/media.cpp']
    inputs+=[old/'results'/x/'raw/pages.i32' for x in ['gpu-001','edge-001']]
    inputs+=[old/'results'/x/'raw/timelines.npz' for x in ['flow-001','edge-flow-001']]
    cmd+=[str(e/'code/media_cache.py'),str(raw),'--workers','2']
elif mode=='sweep':
    files+=[e/'code'/n for n in ('media_cache.py','scale.py','precise.py','calibrate.py','landing.py')]+[old/'code/media.cpp']
    inputs+=[old/'results'/x/'raw/pages.i32' for x in ['gpu-001','edge-001']]
    inputs+=[old/'results'/x/'raw/policies.csv' for x in ['flow-001','edge-flow-001']]
    for x in sys.argv[3:]:inputs+=list((e/'results'/x/'raw').glob('*'))
    inputs+=[Path('build/tier30/spann/staged/p35.npz'),Path('build/laion-ivf/scale/data/30m.gt.npy')]
    cmd+=[str(e/'code/precise.py'),str(raw),*sys.argv[3:]]
else: raise ValueError(mode)
manifest=lambda paths:{str(p):sha(p) for p in paths if p.is_file()}
info.update(status='running',started_at=now(),working_directory=str(Path.cwd()),command='bash '+str(e/'code/precise.sh')+' '+shlex.join(sys.argv[1:]),
    environment=env,source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256=manifest(files)),
    config_paths=[str(cfg)],dataset=dict(name='E016 LAION 30M SPANN p35 1024 queries, paired',sha256=manifest(inputs)),
    notes='Raw E016 workload provenance in E016 gpu-001, edge-001. H200 is simulated. Child command: '+shlex.join(cmd))
record.write_text(json.dumps(info,indent=2)+'\n')
with (raw/'stdout.log').open('x') as log:
    try:rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
    except Exception: traceback.print_exc(file=log);rc=1
if gpu:env.update(gpu_end=smi())
dig=manifest(sorted(raw.iterdir()))
info.update(status='completed' if not rc else 'failed',finished_at=now(),exit_code=rc,raw_paths=list(dig),raw_sha256=dig)
record.write_text(json.dumps(info,indent=2)+'\n')
print((raw/'stdout.log').read_text()[-950:])
sys.exit(rc)
