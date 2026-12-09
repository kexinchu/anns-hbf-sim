"""Run actual-GPU test candidates with frozen train-only bank maps; remote only."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import socket
assert socket.gethostname().startswith('cloudsys01')
from pathlib import Path
import subprocess,sys,json,hashlib,concurrent.futures,time
import numpy as np
r=Path('/home/kec23008/ivf-shared-layout-2026-11-18');d=r/'t2i';out=d/'batch_replay_banks';out.mkdir(exist_ok=True)
freeze=json.loads((d/'bank_frozen_selection.json').read_text())
methods=['recursive_geometry_trainedbank','query_metric_trainedbank']
for name in methods:
 p=d/'bank_frozen_layouts'/f'{name}.npy';array=np.load(p)
 assert hashlib.sha256(array.tobytes()).hexdigest()==freeze['layout_hashes'][name]
 assert np.all(np.bincount(array)==5)
jobs=[(op,batch,name) for op in ['p256_r1024','p128_r2048'] for batch in [1,32,128] for name in methods]
def run(job):
 op,batch,name=job;target=out/f'{op}_b{batch}_{name}.json';log=target.with_suffix('.log')
 command=[sys.executable,str(r/'baseline/evaluate_batches.py'),'--candidates',str(d/f'gpu_t2i_test_{op}_b{batch}_candidates.npz'),'--layout',str(d/'bank_frozen_layouts'/f'{name}.npy'),'--batch',str(batch),'--output',str(target)]
 with log.open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
 return {'op':op,'batch':batch,'method':name,'output':str(target)}
start=time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 for future in concurrent.futures.as_completed([pool.submit(run,j) for j in jobs]):print(json.dumps({'completed':future.result(),'elapsed_s':time.time()-start}),flush=True)
print('COMPLETE',flush=True)
