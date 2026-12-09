import socket,json,sys
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
sys.path.insert(0,'/home/kec23008/hbf-gemm-sense-2026-11-23');from model import Bank
P=Path(__file__).resolve().parent;out=[]
for name in ['native','page_L128','blockpq_L1024','blockpq_L2048']:
 f=P/f'test_{name}.json'
 if not f.exists():continue
 rr=json.loads(f.read_text())
 if len(rr)!=64:continue
 for nb,tr in [(512,12.),(4096,12.),(512,0.)]:
  vals=[]
  for z in rr:
   a=np.load(P/f'trace_{name}_{z["start"]}.npz');pp=a['pages'];ends=a['ends'] if 'ends' in a else [len(pp)];bank=Bank(nb,tr,3e12);t=0.;off=0
   for end in ends:
    p=pp[off:end].copy();off=end
    if len(p):t=bank.wait(bank.submit(p,t))
   stats=bank.stats();bank.close();assert int(stats[2])==0
   # Relax all dependencies and set GPU work to zero; same page trace, no duplicate elimination beyond recorded cache.
   ideal=max(float(np.bincount(pp%nb,minlength=nb).max())*tr/1000,len(pp)*4096/3e12*1000)
   gpu=z.get('gpu_compute_ms',z.get('gpu_distance_ms',0))+z.get('gpu_gather_ms',0)
   vals.append(dict(phase_barrier_hbf_ms=t,zero_gpu_ideal_bank_lower_bound_ms=ideal,gpu_plus_serial_hbf_ms=t+gpu))
  out.append(dict(name=name,banks=nb,sense_us=tr,**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}))
(P/'sensitivity.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
