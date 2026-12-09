"""Audit exact-distance ties and candidate-prefix recall monotonicity remotely."""
from pathlib import Path
import json,struct
import numpy as np
R=Path(__file__).resolve().parent;D=R/'data'
meta=json.loads((D/'manifest.json').read_text())
with open(meta['base'],'rb') as f:n,d=struct.unpack('<II',f.read(8))
x=np.memmap(meta['base'],dtype='<f4',mode='r',offset=8,shape=(n,d))
q=np.load(D/'validation_queries.npz')['queries'];gt=np.load(D/'validation_gt.npz')['ids']
gt_exact=np.square(x[gt].astype(np.float64)-q[:,None,:].astype(np.float64)).sum(axis=2)
threshold=gt_exact.max(axis=1)
report=[]
for codec in ('pq12','pq24'):
 for probes in (32,64,128,256):
  path=D/('validation_'+('pq24_' if codec=='pq24' else '')+'p'+str(probes)+'_candidates.npz')
  ids=np.load(path)['ids']
  dd=np.empty(ids.shape,dtype=np.float64)
  for lo in range(0,len(q),64):dd[lo:lo+64]=np.square(x[ids[lo:lo+64]].astype(np.float64)-q[lo:lo+64,None,:].astype(np.float64)).sum(axis=2)
  assert all(len(set(v))==len(v) for v in ids)
  previous=np.zeros(len(q))
  for width in (16,32,64,128,256,512):
   # Tie acceptance is exact equality to recomputed FP64 GT boundary, no tolerance.
   good=(dd[:,:width]<=threshold[:,None])
   tied=(dd[:,:width]==threshold[:,None])
   recall=np.minimum(10,good.sum(axis=1))/10
   assert np.all(recall>=previous)
   previous=recall
   ranks=np.argsort(dd[:,:width],axis=1,kind='stable')[:,:10]
   out=np.take_along_axis(ids[:,:width],ranks,axis=1)
   strict=np.asarray([len(set(a)&set(b))/10 for a,b in zip(out,gt)])
   report.append(dict(codec=codec,nprobe=probes,rerank=width,tie_aware_recall=float(recall.mean()),strict_id_recall=float(strict.mean()),fraction_ge90=float(np.mean(recall>=.9)),queries_with_boundary_ties=int(np.sum(tied.sum(axis=1)>1)),tolerance=0))
print(json.dumps(report,indent=2),flush=True)
(D/'quality_tie_audit.json').write_text(json.dumps(report,indent=2)+'\n')
