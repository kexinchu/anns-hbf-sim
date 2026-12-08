import socket,time,subprocess,os,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
p=Path(__file__).resolve().parent;counts=np.load(p/'producer/data/imi-layout.npz')['counts'];py='/home/kec23008/miniconda3/envs/gpu-anns/bin/python'
expected={str(p/'producer/resident8'/f'full_pq8x8_file{d}.bin'):int(counts[d::2].sum())*8 for d in (0,1)}
def state(**kw):(p/'integrated_state.json').write_text(json.dumps(kw,indent=2))
state(state='waiting_for_full_index',expected=expected)
while not all(Path(n).exists() and Path(n).stat().st_size==size for n,size in expected.items()):time.sleep(10)
while True:
 v=subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
 if int(v[0])<200 and int(v[1])<5:break
 time.sleep(10)
env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='1';env['OPENBLAS_NUM_THREADS']='8'
for name,args in [('integrated_smoke_run',['--smoke']),('integrated_run',['--repetitions','2'])]:
 state(state=name)
 with (p/(name+'.log')).open('w') as f:rc=subprocess.call([py,str(p/'full_driver.py'),*args],stdout=f,stderr=subprocess.STDOUT,env=env)
 if rc:state(state='failed',phase=name,returncode=rc);raise SystemExit(rc)
state(state='complete',scope='Integrated measured stages and exact answers; HBF latency still requires explicit model.')
