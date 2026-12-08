"""Cold final-candidate service model and admissible dependency lower bounds."""
from pathlib import Path
import importlib.util,json
import numpy as np
R=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('sim',R.parent/'hbf-anns-strict-2026-11-02/simulate.py')
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);m.checks()
ids=np.load(R/'candidates-rabitq7-p1024-test.npz')['ids'][:,:16];rows=[]
for B in (64,256,1024):
 for tr in (5.,12.,20.):
  for batch in (1,16,128):
   for credit in (16,2*(B//16)):
    vals=[]
    for lo in range(0,len(ids),batch):
     qs=[{int(p):4096 for p in set(row//2)} for row in ids[lo:lo+batch]]
     z=m.simulate(qs,banks=B,channels=16,tr=tr,cbw=24000.,slots=2,full=True,outstanding=credit)
     pages=np.array(sorted(set(p for q in qs for p in q)),dtype=np.int64)
     bank=np.bincount(pages%B,minlength=B);ch=np.bincount((pages%B)%16,minlength=16)
     # All cold pages require t_R before ANY page can output. Each bank's last
     # page also requires its own final transfer after its sense chain.
     lb=max(z['lb_us'],tr+float(ch.max())*4096/24000.,float(bank.max())*tr+4096/24000.)
     assert z['service_us']+1e-8>=lb
     vals.append((z['service_us'],lb,z['service_us']/lb,z['pages']))
    a=np.array(vals)
    rows.append(dict(banks=B,sense_us=tr,batch=batch,per_channel_credits=credit,
         mean_service_us=float(a[:,0].mean()),mean_dependency_LB_us=float(a[:,1].mean()),
         maximum_possible_pure_scheduling_speedup=float(a[:,2].max()),
         median_pages=float(np.median(a[:,3])),samples=len(a),
         evidence='model only: fixed final candidates, cold, full-page output, no GPU/SLO/thermal calibration'))
(R/'gpu_candidate_io_model.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps([r for r in rows if r['banks']==256 and r['sense_us']==12 and r['per_channel_credits']==32],indent=2))
