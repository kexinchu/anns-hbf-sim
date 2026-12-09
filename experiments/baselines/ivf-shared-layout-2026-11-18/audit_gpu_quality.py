"""Remote FP64 rerank of actual GPU IVF candidates."""
import json,struct
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;D=R/'data'
meta=json.loads((D/'manifest.json').read_text())
with open(meta['base'],'rb') as f:n,d=struct.unpack('<II',f.read(8))
x=np.memmap(meta['base'],dtype='<f4',mode='r',offset=8,shape=(n,d))
q=np.load(D/'validation_queries.npz')['queries'];gt=np.load(D/'validation_gt.npz')['ids']
threshold=np.square(x[gt].astype(np.float64)-q[:,None,:].astype(np.float64)).sum(axis=2).max(axis=1)
rows=[]
for codec,fn in [('pq12','gpu_validation_b1_candidates.npz'),('pq24','gpu_pq24_validation_b1_candidates.npz')]:
 ids=np.load(D/fn)['ids'];exact=np.empty(ids.shape,dtype=np.float64)
 for lo in range(0,len(q),64):exact[lo:lo+64]=np.square(x[ids[lo:lo+64]].astype(np.float64)-q[lo:lo+64,None,:].astype(np.float64)).sum(axis=2)
 out=np.take_along_axis(ids,np.argsort(exact,axis=1,kind='stable')[:,:10],axis=1)
 strict=np.asarray([len(set(a)&set(b))/10 for a,b in zip(out,gt)])
 tie=np.minimum(10,(exact<=threshold[:,None]).sum(axis=1))/10
 rows.append(dict(codec=codec,recall10=float(strict.mean()),tie_aware_recall=float(tie.mean()),fraction_ge90=float(np.mean(tie>=.9)),queries=len(q),precision='FP64',tolerance=0))
(R/'gpu_quality_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)
