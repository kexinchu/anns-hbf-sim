"""Validation-frozen PQ24 trace and FP64 quality on independent splits."""
from pathlib import Path
import hashlib,json,struct,time
import numpy as np
import faiss
R=Path(__file__).resolve().parent;D=R/'data'
faiss.omp_set_num_threads(16)
meta=json.loads((D/'manifest.json').read_text())
with open(meta['base'],'rb') as f:n,d=struct.unpack('<II',f.read(8))
x=np.memmap(meta['base'],dtype='<f4',mode='r',offset=8,shape=(n,d))
index=faiss.read_index(str(D/'ivf4096_pq24.faiss'));index.nprobe=64
labels=np.load(D/'base_labels.npy',mmap_mode='r')
(D/'selection_pq24.json').write_text(json.dumps(dict(nprobe=64,rerank=64,source='FP64 validation-only quality audit',recall_target=.95,fraction_ge90_target=.9),indent=2)+'\n')
rows=[]
for split in ('train','validation','test'):
 data=np.load(D/(split+'_queries.npz'));q=data['queries']
 t=time.perf_counter();scores,ids=index.search(q,64);elapsed=time.perf_counter()-t
 exact=np.square(x[ids].astype(np.float64)-q[:,None,:].astype(np.float64)).sum(axis=2)
 results=np.take_along_axis(ids,np.argsort(exact,axis=1,kind='stable')[:,:10],axis=1)
 pds,probes=index.quantizer.search(q,index.nprobe)
 np.savez_compressed(D/(split+'_pq24_trace.npz'),ids=ids,scores=scores,exact=exact,results=results,queries=q,query_ids=data['query_ids'],probes=probes,probe_distances=pds,candidate_lists=labels[ids])
 row=dict(split=split,nprobe=64,rerank=64,queries=len(q),search_seconds=elapsed)
 if split!='train':
  gt=np.load(D/(split+'_gt.npz'))['ids']
  ref=np.square(x[gt].astype(np.float64)-q[:,None,:].astype(np.float64)).sum(axis=2).max(axis=1)
  good=np.minimum(10,(exact<=ref[:,None]).sum(axis=1))/10
  strict=[len(set(a)&set(b))/10 for a,b in zip(results,gt)]
  row.update(recall10=float(np.mean(strict)),tie_aware_recall=float(good.mean()),fraction_ge90=float(np.mean(good>=.9)),distance_precision='float64',tolerance=0)
 rows.append(row);print(row,flush=True)
(R/'extraction_pq24_results.json').write_text(json.dumps(rows,indent=2)+'\n')
# Correct prior FP32 quality labels without changing any frozen PQ12 candidate IDs.
corrected=[]
for split in ('validation','test'):
 trace=np.load(D/(split+'_trace.npz'));q=trace['queries'];ids=trace['ids']
 gt=np.load(D/(split+'_gt.npz'))['ids']
 ref=np.square(x[gt].astype(np.float64)-q[:,None,:].astype(np.float64)).sum(axis=2).max(axis=1)
 exact=np.empty(ids.shape,dtype=np.float64)
 for lo in range(0,len(q),64):exact[lo:lo+64]=np.square(x[ids[lo:lo+64]].astype(np.float64)-q[lo:lo+64,None,:].astype(np.float64)).sum(axis=2)
 results=np.take_along_axis(ids,np.argsort(exact,axis=1,kind='stable')[:,:10],axis=1)
 good=np.minimum(10,(exact<=ref[:,None]).sum(axis=1))/10
 strict=[len(set(a)&set(b))/10 for a,b in zip(results,gt)]
 corrected.append(dict(split=split,recall10=float(np.mean(strict)),tie_aware_recall=float(good.mean()),fraction_ge90=float(np.mean(good>=.9)),distance_precision='float64',tolerance=0))
(R/'pq12_corrected_quality.json').write_text(json.dumps(corrected,indent=2)+'\n')
print('PQ24_EXTRACTION_COMPLETE',flush=True)
