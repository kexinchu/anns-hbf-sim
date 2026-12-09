"""Validation-only stronger coarse partition, no test-driven selection."""
from pathlib import Path
import json,time,struct
import numpy as np
import faiss
R=Path(__file__).resolve().parent;D=R/'data'
faiss.omp_set_num_threads(16)
meta=json.loads((D/'manifest.json').read_text())
with open(meta['base'],'rb') as f:n,d=struct.unpack('<II',f.read(8))
x=np.array(np.memmap(meta['base'],dtype='<f4',offset=8,shape=(n,d),mode='r'),copy=True)
path=D/'ivf16384_pq24.faiss'
if path.exists():index=faiss.read_index(str(path))
else:
 index=faiss.IndexIVFPQ(faiss.IndexFlatL2(d),d,16384,24,8)
 index.cp.seed=20261118;index.cp.niter=15;index.pq.cp.seed=20261118;index.pq.cp.niter=15
 sample=np.random.default_rng(20261118).choice(n,655360,replace=False)
 print('training',time.time(),flush=True);index.train(np.ascontiguousarray(x[sample]));print('trained',time.time(),flush=True)
 for lo in range(0,n,200000):index.add(np.ascontiguousarray(x[lo:lo+200000]))
 faiss.write_index(index,str(path));print('indexed',time.time(),flush=True)
q=np.load(D/'validation_queries.npz')['queries'];gt=np.load(D/'validation_gt.npz')['ids']
threshold=np.square(x[gt].astype(np.float64)-q[:,None,:].astype(np.float64)).sum(axis=2).max(axis=1)
rows=[]
for probes in (16,32,64,128,256,512):
 index.nprobe=probes;t=time.perf_counter();scores,ids=index.search(q,256);elapsed=time.perf_counter()-t
 exact=np.square(x[ids].astype(np.float64)-q[:,None,:].astype(np.float64)).sum(axis=2)
 for width in (32,64,128,256):
  good=np.minimum(10,(exact[:,:width]<=threshold[:,None]).sum(axis=1))/10
  rows.append(dict(nlist=16384,nprobe=probes,rerank=width,recall=float(good.mean()),fraction_ge90=float(np.mean(good>=.9)),search256_s=elapsed,fp64=True,tolerance=0))
 print(rows[-4:],flush=True)
 np.savez_compressed(D/('validation_n16384_p'+str(probes)+'_candidates.npz'),ids=ids,scores=scores)
(D/'validation_n16384_grid.json').write_text(json.dumps(rows,indent=2)+'\n')
print('COMPLETE',flush=True)
