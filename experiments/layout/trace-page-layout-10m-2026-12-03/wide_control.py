"""Pre-followup-result width16 control; no layout refit."""
import json
import numpy as np
from runner import P,Engine,summary
F=P/'followup';assert (F/'final.json').exists();assert not (F/'wide.json').exists()
m=json.loads((P/'inputs.json').read_text());n=m['N'];d=m['D']
x=np.memmap(m['base'],'f4',mode='r',shape=(25_000_000,d))[:n];g=np.memmap(m['graph'],'u4',mode='r',shape=(n,64));e=Engine(x,g)
q=np.load(F/'queries.npy')[4096:];gt=np.load(F/'gt.npz')['ids'][4096:];rows=[]
for name in ('graph_bnp','train_paths'):
 z=np.load(P/f'layout_{name}.npz');layout=(z['perm'],z['inv'],3)
 for L in (64,80,96,112,128,144,160,192,256):
  a,s,_,secs=e.run(q,layout,L=L,width=16)
  np.savez(F/f'test_{name}_w16_L{L}.npz',answers=a,stats=s)
  r=dict(layout=name+'_w16',split='test',L=L,**summary(a,s,gt,secs));rows.append(r);print(json.dumps(r),flush=True)
(F/'wide.json').write_text(json.dumps(dict(rows=rows,width=16,purpose='concurrency control, frozen before follow-up test results'),indent=2))
