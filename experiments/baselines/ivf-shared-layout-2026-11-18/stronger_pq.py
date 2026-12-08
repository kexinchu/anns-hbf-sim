"""Compatible stronger PQ24 quality screen using the same trained coarse partition."""
from pathlib import Path
import json,time,struct
import numpy as np
import faiss
R=Path(__file__).resolve().parent;D=R/'data'
faiss.omp_set_num_threads(16)
meta=json.loads((D/'manifest.json').read_text())
with open(meta['base'],'rb') as f:n,d=struct.unpack('<II',f.read(8))
x=np.memmap(meta['base'],dtype='<f4',offset=8,shape=(n,d),mode='r')
old=faiss.read_index(str(D/'ivf4096_pq12.faiss'))
path=D/'ivf4096_pq24.faiss'
if path.exists():index=faiss.read_index(str(path))
else:
 index=faiss.IndexIVFPQ(faiss.clone_index(old.quantizer),d,4096,24,8)
 index.cp.seed=20261118;index.pq.cp.seed=20261118;index.pq.cp.niter=15
 sample=np.load(D/'quantizer_train_ids.npy')
 x=np.array(x,copy=True)
 print('train_start',flush=True);index.train(np.ascontiguousarray(x[np.sort(sample)]));print('train_end',flush=True)
 for lo in range(0,n,200000):index.add(np.ascontiguousarray(x[lo:lo+200000]))
 faiss.write_index(index,str(path));print('index_saved',flush=True)
q=np.load(D/'validation_queries.npz')['queries'];gt=np.load(D/'validation_gt.npz')['ids']
rows=[]
for probes in (32,64,128,256):
 index.nprobe=probes;t=time.perf_counter();scores,ids=index.search(q,512);dt=time.perf_counter()-t
 exact=np.square(x[ids]-q[:,None,:]).sum(axis=2)
 for width in (16,32,64,128,256,512):
  result=np.take_along_axis(ids[:,:width],np.argsort(exact[:,:width],axis=1)[:,:10],axis=1)
  recall=np.asarray([len(set(a)&set(b))/10 for a,b in zip(result,gt)])
  rows.append(dict(nprobe=probes,rerank=width,recall=float(recall.mean()),fraction_ge90=float(np.mean(recall>=.9)),search512_s=dt))
 print(rows[-6:],flush=True)
 np.savez_compressed(D/('validation_pq24_p'+str(probes)+'_candidates.npz'),ids=ids,scores=scores)
(D/'validation_pq24_grid.json').write_text(json.dumps(rows,indent=2)+'\n')
print('COMPLETE',flush=True)
