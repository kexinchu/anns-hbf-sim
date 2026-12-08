"""Finish the pending frozen-SET controls, validation only. Remote CPU execution."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket
assert socket.gethostname().startswith('cloudsys01')
import hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np

r=Path('/home/kec23008/ivf-shared-layout-2026-11-18')
d=r/'t2i'
layout=d/'hyperpage_layouts/set_train32768_frozen.npy'
record=layout.with_suffix('.json')
pid=4175465
while True:
    try:os.kill(pid,0)
    except ProcessLookupError:break
    time.sleep(15)
assert record.exists() and layout.exists(), 'Optimizer terminated without complete output'
report=json.loads(record.read_text())
assert hashlib.sha256(layout.read_bytes()).hexdigest()==report['output_sha256']
mapped=layout.with_name('set_train32768_frozen_trainedbank.npy')
assert not mapped.exists(), 'Refuse overwriting a previous bank fit'
command=[sys.executable,str(r/'baseline/bank_one_layout.py'),'--layout',str(layout),'--train',str(d/'gpu_t2i_train_p256_r1024.npz'),'--output',str(mapped)]
with (d/'hyperpage_frozen_bank.log').open('w') as f:
    subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
for name,path in [('frozen',layout),('frozen_bank',mapped)]:
    command=[sys.executable,str(r/'baseline/evaluate_batches.py'),'--candidates',str(d/'validation_p256_r1024_trace.npz'),'--layout',str(path),'--batch','1','--output',str(d/f'hyperpage_{name}_validation.json')]
    with (d/f'hyperpage_{name}_validation.log').open('w') as f:
        subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
names=['geometry','geometry_bank','normal','normal_bank','frozen','frozen_bank']
data={name:json.loads((d/f'hyperpage_{name}_validation.json').read_text()) for name in names}
reference=data['geometry_bank']
base=np.array([q['service_us'] for q in reference['rows']])
summary={'split':'validation','queries':len(base),'candidate_sha256':reference['candidate_sha256'],'scope':'Six frozen layout/bank controls; no test selection or test evaluation performed by this driver','methods':{}}
for name,z in data.items():
    assert z['candidate_sha256']==reference['candidate_sha256']
    a=np.array([q['service_us'] for q in z['rows']])
    assert len(a)==len(base)==1024
    summary['methods'][name]={'means':z['means'],'saving_vs_geometry_bank_us':float((base-a).mean()),'layout_sha256':z['layout_sha256']}
(d/'hyperpage_complete_validation_comparison.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
