"""T2I PQ40 baseline shares coarse partition, uses validation only."""
from pathlib import Path
import json,time,struct
import numpy as np
import faiss
R=Path(__file__).resolve().parent;D=R/'t2i';faiss.omp_set_num_threads(8)
meta=json.loads((D/'manifest.json').read_text())
with open(meta['base'],'rb') as f:n,d=struct.unpack('<II',f.read(8))
x=np.array(np.memmap(meta['base'],dtype='<f4',mode='r',offset=8,shape=(n,d)),copy=True)
path=D/'ivf4096_pq40.faiss'
if path.exists():index=faiss.read_index(str(path))
else:
 old=faiss.read_index(str(D/'ivf4096_pq20.faiss'))
 index=faiss.IndexIVFPQ(faiss.clone_index(old.quantizer),d,4096,40,8,faiss.METRIC_INNER_PRODUCT)
 index.pq.cp.seed=20261118;index.pq.cp.niter=15
 sample=np.load(D/'quantizer_train_ids.npy')
 print('training',time.time(),flush=True);index.train(np.ascontiguousarray(x[sample]));print('trained',time.time(),flush=True)
 for lo in range(0,n,200000):index.add(np.ascontiguousarray(x[lo:lo+200000]))
 faiss.write_index(index,str(path));print('indexed',time.time(),flush=True)
q=np.load(D/'validation_queries.npz')['queries'];gt=np.load(D/'validation_gt.npz')['ids']
threshold=np.einsum('qkd,qd->qk',x[gt].astype(np.float64),q.astype(np.float64)).min(axis=1)
labels=np.load(D/'base_labels.npy');rows=[]
for probes in (16,32,64,128,256):
 index.nprobe=probes;t=time.perf_counter();scores,ids=index.search(q,2048);elapsed=time.perf_counter()-t
 exact=np.empty(ids.shape,dtype=np.float64)
 for lo in range(0,len(q),64):exact[lo:lo+64]=np.einsum('qkd,qd->qk',x[ids[lo:lo+64]].astype(np.float64),q[lo:lo+64].astype(np.float64))
 _,qlists=index.quantizer.search(q,probes)
 routing=[np.isin(labels[g],pl).mean() for g,pl in zip(gt,qlists)]
 for width in (32,64,128,256,512,1024,2048):
  good=np.minimum(10,(exact[:,:width]>=threshold[:,None]).sum(axis=1))/10
  rows.append(dict(nprobe=probes,rerank=width,recall=float(good.mean()),fraction_ge90=float(np.mean(good>=.9)),routing_recall=float(np.mean(routing)),search2048_s=elapsed,fp64=True,tolerance=0))
 print(rows[-7:],flush=True)
 np.savez_compressed(D/('validation_pq40_p'+str(probes)+'_candidates.npz'),ids=ids,scores=scores)
(D/'validation_pq40_grid.json').write_text(json.dumps(rows,indent=2)+'\n');print('COMPLETE',flush=True)
