"""Append-only registered launcher, called under gpu-reserve.sh."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,platform,subprocess,sys,shlex,traceback,shutil
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def smi():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu','--format=csv'],text=True).strip()
e=Path('experiments/E028_bank-feedback')
def exp(n):return next(e.parent.glob('E%03d_*'%n))
rid,mode=sys.argv[1:3]
raw=e/'results'/rid/'raw'
record=raw.parent/'run.json'
info=json.loads(record.read_text())
assert info['status']=='pending' and not any(raw.iterdir())
assert mode in ('gpu','hot','smoke')
gpu=True
cfg=e/'configs/gpu.json'
base=e.parent/'laion-ivf-rabitq/tier-frontier'
db=Path('build/tier30/spann')
files=[cfg,exp(16)/'configs/grid.json',*(e/'code'/x for x in ['gpu.py','gpu-run.py','gpu-reserve.sh','prefix.cu'])]
files+=[exp(k)/'code'/n for k,n in [(8,'layout.cu'),(13,'select.cu'),(16,'bench.py'),(18,'stream.cu'),(21,'front.cu'),(22,'fuse.cu'),(22,'split.cu'),(23,'filter.cu'),(25,'shared.cu')]]
files+=[base/f for f in ['spann30_query.py','spann30_query.cu','graph30/env.sh']]
inputs=[exp(k)/'results'/f for k,f in [(4,'layout-001/raw/input-sha256.json'),(20,'owners-001/raw/summary.json'),(25,'gpu-001/run.json'),(25,'gpu-001/raw/trace.npz'),(25,'gpu-001/raw/old.pages.i32'),(25,'gpu-001/raw/masks.u8')]]
inputs+=[db/f for f in ['staged/p35.npz','directory.npz','posting_ids.i32','index/SPTAGHeadVectors.bin','index/HeadIndex/graph.bin','index/HeadIndex/tree.bin']]
inputs+=[Path('build/laion-ivf')/f for f in ['scale/data/30m.gt.npy','graph-v1/query.npy']]
env=dict(host=platform.platform(),python=sys.version,lock='build/laion-ivf/scale/data/30m.gpu.lock',compiler=subprocess.getoutput('g++ --version').splitlines()[0])
script='gpu-hot.py' if mode=='hot' else 'gpu.py'
if mode=='hot':
    prev=e/'results/gpu-001'
    assert json.loads((prev/'run.json').read_text())['status']=='completed'
    inputs.extend([prev/'run.json',prev/'raw/timing.csv',*(prev/'raw').glob('p*.u8')])
    files.append(e/'code/gpu-hot.py')
cmd=[sys.executable,'-B',str(e/'code'/script),str(raw),mode]
env.update(gpu_start=smi(),gpu_processes=subprocess.getoutput('nvidia-smi --query-compute-apps=pid,used_memory --format=csv'))
assert len(env['gpu_processes'].splitlines())==1,env
file=db/'posting.f16.img';stat=file.stat()
env['fixture']=[str(file),stat.st_size,stat.st_mtime_ns]
snap=e/'configs/gpu-versions'/rid
snap.mkdir(parents=True,exist_ok=False)
for f in list(files):
    if f.parent==e/'code' or f==cfg:
        shutil.copyfile(f,snap/f.name)
        files.append(snap/f.name)
def manifest(paths):return {str(p):sha(p) for p in paths if p.is_file()}
info.update(status='running',started_at=now(),working_directory=str(Path.cwd()),command='bash '+str(e/'code/gpu-reserve.sh')+' '+shlex.join(sys.argv[1:]),
    environment=env,source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sha256=manifest(files)),
    config_paths=[str(cfg)],dataset=dict(name='E016 LAION 30M SPANN p35 1024 paired queries',sha256=manifest(inputs)),
    notes='Physical E004 pages, E025 routing and keys. Local RTX GPU only. Child command '+shlex.join(cmd))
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
