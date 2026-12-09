import os,subprocess,time,socket,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03/cuvs-support')
uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
def check(allowed):
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 return [s for s in rows if s.split(',')[0].strip()==uuid and int(s.split(',')[1]) not in allowed]
t=time.monotonic()
while time.monotonic()-t<60:
 assert not check(set()),'Foreign GPU context';time.sleep(2)
assert not (r/'packed-gate-runtime.log').exists()
with (r/'packed-gate-runtime.log').open('w') as log:
 p=subprocess.Popen(['/dev/shm/hbf-nav-budget2g-kec23008-20261203/cuvs2610/bin/python','-c','import json; from packed_topk_gate import run_gate; print(json.dumps(run_gate()))'],stdout=log,stderr=subprocess.STDOUT,cwd=r,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
 while p.poll() is None:
  if check({p.pid,os.getpid()}):p.terminate();p.wait();raise RuntimeError('Foreign context; stopped owned packed sort gate')
  time.sleep(.5)
(r/'packed-gate-exit.json').write_text(json.dumps({'exit':p.returncode,'scope':'tiny capability/kernel support only; no performance'}))
raise SystemExit(p.returncode)
