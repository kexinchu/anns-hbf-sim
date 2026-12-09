"""Remote frozen-parameter traces. Ordinary IVF candidates are all ready after search."""
from pathlib import Path
import json,time,hashlib,struct
import faiss
import numpy as np
R=Path(__file__).resolve().parent
D=R/'data'
faiss.omp_set_num_threads(16)
def matrix(path):
 with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,d))
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
selection=json.loads((D/'selection.json').read_text())
index=faiss.read_index(str(D/'ivf4096_pq12.faiss'))
index.nprobe=selection['nprobe']
width=selection['rerank']
meta=json.loads((D/'manifest.json').read_text())
x=matrix(Path(meta['base']))
labels=np.load(D/'base_labels.npy',mmap_mode='r')
rows=[]
for split in ('train','validation','test'):
 data=np.load(D/(split+'_queries.npz'));qq=data['queries']
 start=time.perf_counter();scores,ids=index.search(qq,width)
 elapsed=time.perf_counter()-start
 probe_distances,probes=index.quantizer.search(qq,index.nprobe)
 exact=np.square(x[ids]-qq[:,None,:]).sum(axis=2)
 order=np.argsort(exact,axis=1)[:,:10]
 results=np.take_along_axis(ids,order,axis=1)
 np.savez_compressed(D/(split+'_trace.npz'),query_ids=data['query_ids'],queries=qq,ids=ids,scores=scores,exact=exact,results=results,probes=probes,probe_distances=probe_distances,candidate_lists=labels[ids])
 row=dict(split=split,queries=len(qq),search_wall_seconds=elapsed,nprobe=index.nprobe,width=width,semantics='all candidates ready after IVF-PQ search; no graph frontier or fictitious serial mini-batch')
 if split!='train':
  gt_path=D/(split+'_gt.npz')
  if gt_path.exists():gt=np.load(gt_path)['ids']
  else:
   print('exact GT',split,flush=True)
   flat=faiss.IndexFlatL2(x.shape[1]);flat.add(np.asarray(x))
   dist,gt=flat.search(qq,10);del flat
   np.savez(gt_path,ids=gt,distances=dist)
  recall=[len(set(a)&set(b))/10 for a,b in zip(results,gt)]
  row['recall10']=float(np.mean(recall))
  row['fraction_ge90']=float(np.mean(np.asarray(recall)>=.9))
 rows.append(row)
 print(row,flush=True)
(R/'extraction_results.json').write_text(json.dumps(rows,indent=2)+'\n')
files=['ivf4096_pq12.faiss','base_labels.npy','centroids.npy','selection.json','manifest.json']
files += [s+suffix for s in ('train','validation','test','confirmation') for suffix in ('_queries.npz',)]
files += [s+'_trace.npz' for s in ('train','validation','test')]
(D/'hashes.json').write_text(json.dumps({f:sha(D/f) for f in files},indent=2)+'\n')
print('EXTRACTION_COMPLETE',flush=True)
