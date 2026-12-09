import numpy as np,faiss,json
from pathlib import Path
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18')
faiss.omp_set_num_threads(8)
idx=faiss.read_index(str(R/'refine_inputs/ivf4096_pq40.faiss'))
q=np.load(R/'refine_inputs/test_queries.npz')['queries']
_,lists=idx.quantizer.search(q,256)
sizes=np.array([idx.invlists.list_size(i) for i in range(idx.nlist)])
ids=np.load(R/'gpu_t2i_test_p256_r1024_b128_candidates.npz')['ids']
out=[]
for b in (32,128,1024):
 rr=[]
 for lo in range(0,len(q),b):
  counts=np.bincount(lists[lo:lo+b].ravel(),minlength=idx.nlist)
  work=(counts*sizes).sum(); unique=sizes[counts>0].sum()
  E=ids[lo:lo+b].size;U=len(np.unique(ids[lo:lo+b]))
  rr.append(dict(rerank_reuse=E/U,rerank_dense_expansion=b*U/E,
   scan_list_reuse=work/unique,scan_distance_evaluations=int(work),
   scan_work_fraction_lists_with_51_queries=float((counts[counts>=51]*sizes[counts>=51]).sum()/work)))
 out.append(dict(batch=b,mean={k:float(np.mean([r[k] for r in rr])) for k in rr[0]},rows=rr))
Path('reuse.json').write_text(json.dumps(out,indent=2));print(json.dumps([{k:v for k,v in r.items() if k!='rows'} for r in out],indent=2))
