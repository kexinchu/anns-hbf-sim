import os,subprocess,time,socket,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys01'
r=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03/cuvs-support')
uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
def check(allowed):
 rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True).splitlines()
 return [s for s in rows if s.split(',')[0].strip()==uuid and int(s.split(',')[1]) not in allowed]
t=time.monotonic()
while time.monotonic()-t<60:
 assert not check(set()),'Foreign GPU context';time.sleep(2)
assert not (r/'vmm-runtime.log').exists()
with (r/'vmm-runtime.log').open('w') as log:
 p=subprocess.Popen([str(r/'vmm_probe')],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'))
 while p.poll() is None:
  if check({p.pid,os.getpid()}):p.terminate();p.wait();raise RuntimeError('Foreign context; stopped owned VMM probe')
  time.sleep(.5)
(r/'vmm-exit.json').write_text(json.dumps({'exit':p.returncode,'scope':'tiny capability/kernel support only; no performance'}))
raise SystemExit(p.returncode)
