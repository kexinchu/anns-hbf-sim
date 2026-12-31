"""Append-only registered launcher, called under reserve.sh."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,platform,subprocess,sys,shlex,traceback,shutil
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def smi():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu','--format=csv'],text=True).strip()
e=Path('experiments/E025_shared-page')
def exp(n):return next(e.parent.glob('E%03d_*'%n))
rid,mode=sys.argv[1:3]
raw=e/'results'/rid/'raw'
record=raw.parent/'run.json'
info=json.loads(record.read_text())
assert info['status']=='pending' and not any(raw.iterdir())
gpu=mode.startswith('gpu') or mode=='profile'
cfg=e/'configs/grid.json'
base=e.parent/'laion-ivf-rabitq/tier-frontier'
db=Path('build/tier30/spann')
files=[cfg,exp(17)/'configs/model.json',exp(16)/'configs/grid.json',*(p for p in (e/'code').glob('*') if p.is_file() and (not gpu or p.name in ['run.py','reserve.sh','gpu.py','shared.cu']))]
files+=[exp(k)/'code'/n for k,n in [(23,'gate.py'),(23,'gate.cpp'),(23,'filter.cu'),(8,'layout.cu'),(11,'transport.cu'),(13,'select.cu'),(16,'bench.py'),(16,'append.cu'),(17,'calibrate.py'),(18,'cost.py'),(22,'fuse.cu'),(22,'split.cu'),(20,'variable.hpp'),(18,'stream.cu'),(21,'front.cu'),(21,'test_service.py'),(21,'service.cpp')]]
files+=[base/f for f in ['spann30_query.py','spann30_query.cu','graph30/env.sh']]
inputs=[exp(k)/'results'/f for k,f in [(4,'layout-001/raw/input-sha256.json'),(16,'gpu-001/raw/trace.npz'),(16,'gpu-001/raw/pages.i32'),(17,'ticks-001/raw/projections.npz'),(18,'sim-001/raw/pieces.npz'),(18,'gpu-001/raw/answers.npz'),(19,'refs-001/run.json'),(20,'owners-001/run.json'),(20,'owners-001/raw/summary.json'),(20,'primary-001/raw/grid.csv')]]
inputs+=[db/f for f in ['staged/p35.npz','directory.npz','posting_ids.i32','index/SPTAGHeadVectors.bin','index/HeadIndex/graph.bin','index/HeadIndex/tree.bin']]
inputs+=[Path('build/laion-ivf')/f for f in ['scale/data/30m.gt.npy','graph-v1/query.npy']]
inputs.extend([exp(22)/'results/parallel-001/raw'/f for f in ['bills.csv','grid.csv','timeline.npz']])
inputs.append(exp(23)/'results/index-003/run.json')
inputs.append(exp(23)/'results/index-003/raw/basis.npy')
if not gpu:
    inputs.extend([exp(21)/'results'/rid/'raw'/file for rid in ['main-001','confirm-001'] for file in ['grid.csv','timeline.npz','calibration.csv']])
    inputs.append(exp(18)/'results/sim-001/raw/gpu_fit.csv')
    inputs.extend([exp(20)/'results/primary-001/raw/gpu_fit.csv',exp(18)/'results/gpu-001/run.json'])
for x in sys.argv[3:]:
    m=e/'results'/x/'run.json'
    if m.exists() and m!=record:
        assert json.loads(m.read_text())['status']=='completed'
        inputs.append(m)
env=dict(host=platform.platform(),python=sys.version,lock='build/laion-ivf/scale/data/30m.gpu.lock' if gpu else '/tmp/anns-hbf-e025-cpu.lock',compiler=subprocess.getoutput('g++ --version').splitlines()[0])
script='gpu' if mode=='profile' else mode
cmd=[sys.executable,'-B',str(e/'code'/(script+'.py')),str(raw),*sys.argv[3:]]
if gpu:
    env.update(gpu_start=smi(),gpu_processes=subprocess.getoutput('nvidia-smi --query-compute-apps=pid,used_memory --format=csv'))
    file=db/'posting.f16.img';stat=file.stat()
    env['fixture']=[str(file),stat.st_size,stat.st_mtime_ns]
if mode=='profile':
    nsys='build/laion-ivf/tools/nsight/opt/nvidia/nsight-systems/2026.5.2/bin/nsys'
    env['nsys']=subprocess.check_output([nsys,'--version'],text=True).strip()
    cmd=[nsys,'profile','--sample=none','--cpuctxsw=none','--trace=cuda,nvtx','--cuda-graph-trace=node','--export=sqlite','--stats=false','-o',str(raw/'gpu'),*cmd,'profile']
snap=e/'configs/versions'/rid
snap.mkdir(parents=True,exist_ok=False)
for f in list(files):
    if f.parent==e/'code' or f==cfg:
        shutil.copyfile(f,snap/f.name)
        files.append(snap/f.name)
def manifest(paths):return {str(p):sha(p) for p in paths if p.is_file()}
info.update(status='running',started_at=now(),working_directory=str(Path.cwd()),command='bash '+str(e/'code/reserve.sh')+' '+shlex.join(sys.argv[1:]),
    environment=env,source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256=manifest(files)),
    config_paths=[str(cfg),str(exp(17)/'configs/model.json')],dataset=dict(name='E016 LAION 30M SPANN p35 1024 paired queries',sha256=manifest(inputs)),
    notes='Existing E016/17/18/19/20/21/22 immutable input archives. Conditional H200+HBF. Child command '+shlex.join(cmd))
record.write_text(json.dumps(info,indent=2)+'\n')
with (raw/'stdout.log').open('x') as log:
    try:rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
    except Exception:traceback.print_exc(file=log);rc=1
if gpu:env.update(gpu_end=smi())
dig=manifest(sorted(raw.iterdir()))
info.update(status='completed' if not rc else 'failed',finished_at=now(),exit_code=rc,raw_paths=list(dig),raw_sha256=dig)
record.write_text(json.dumps(info,indent=2)+'\n')
print((raw/'stdout.log').read_text()[-900:])
sys.exit(rc)
