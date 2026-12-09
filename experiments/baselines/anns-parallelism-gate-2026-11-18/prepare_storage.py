import os,signal,time,shutil,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent;pid=1044330
cmd=Path(f'/proc/{pid}/cmdline')
if cmd.exists():
 assert b'native_sweep.py' in cmd.read_bytes()
 os.kill(pid,signal.SIGTERM)
 for _ in range(100):
  if not cmd.exists():break
  time.sleep(.1)
 assert not cmd.exists()
for old,new in [('results','results_nvme1_partial'),('run.log','run_nvme1_partial.log')]:
 if (root/old).exists():assert not (root/new).exists();(root/old).rename(root/new)
src=Path('/home/kexin/GPU-CPU-ANNS/data/motivation_service/diskann');dst=Path('/data/anns-parallelism-gate-20261118/index');dst.mkdir(parents=True,exist_ok=True)
name='deep10m_disk.index';assert not (dst/name).exists()
begin=time.time();shutil.copyfile(src/name,dst/name)
with open(dst/name,'rb') as f:os.fsync(f.fileno())
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
a=sha(src/name);b=sha(dst/name);assert a==b
for p in src.iterdir():
 if p.name!=name:(dst/p.name).symlink_to(p)
(root/'storage_copy.json').write_text(json.dumps(dict(source=str(src/name),destination=str(dst/name),sha256=a,seconds=time.time()-begin,reason='NVMe1 throughput changed by an order of magnitude; preserve partial run, do not attribute cause'),indent=2));print('COPY_VERIFIED',flush=True)
