"""Remote read-only routing/traffic ceiling, no new codec quality claim."""
import socket,json
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
r=Path('/data/bigann1b-gate');centers=np.load(r/'imi-centers.npz')['centers'];counts=np.load(r/'imi-layout.npz')['counts'];q=np.memmap(r/'query.bin','u1','r',offset=8,shape=(10000,128));norm=(centers**2).sum(2)
selected=np.random.default_rng(20261118).choice(10000,128,False);rows=[]
for qi in selected:
 x=q[qi].astype('f4');d=[norm[j]-2*centers[j]@x[j*64:j*64+64] for j in (0,1)];dist=(d[0][:,None]+d[1][None,:]).ravel();cells=np.argpartition(dist,316)[:317];n=counts[cells]
 row={'qid':int(qi),'selected_vectors':int(n.sum())}
 for size in (8,16,32):
  pages=int(((n*size+4095)//4096).sum());row[f'code{size}_pages']=pages;row[f'code{size}_bytes']=pages*4096
 rows.append(row)
summary={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='qid'}
out=dict(host=socket.gethostname(),probes=317,queries=128,summary=summary,rows=rows,scope='read-only exact routed list counts; high-precision code quality and timing unmeasured')
Path('/home/kexin/ivf-shared-layout-2026-11-18/bigann_code_ceiling.json').write_text(json.dumps(out,indent=2));print(summary)
