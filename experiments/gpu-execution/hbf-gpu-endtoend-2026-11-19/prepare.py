import numpy as np,faiss,json,time,hashlib
from pathlib import Path
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs');faiss.omp_set_num_threads(8)
source=np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/query.test.8M.fbin',dtype='<f4',mode='r',offset=8,shape=(8000000,200))
seen=set()
for f in ['train_queries.npz','validation_queries.npz','test_queries.npz']:
 seen.update(x.tobytes() for x in np.load(R/f)['queries'])
selected=[]
for i in range(10000,20000):
 key=source[i].tobytes()
 if key not in seen:selected.append(i);seen.add(key)
 if len(selected)==2048:break
assert len(selected)==2048
qids=np.array(selected,dtype=np.int64);q=np.array(source[qids],copy=True)
for f in ['test_queries.npz','validation_queries.npz']:
 assert not np.intersect1d(qids,np.load(R/f)['query_ids']).size
idx=faiss.read_index(str(R/'ivf4096_pq40.faiss'));s=np.array([idx.invlists.list_size(i) for i in range(4096)],np.int64);off=np.r_[0,np.cumsum(s)]
ids=np.concatenate([faiss.rev_swig_ptr(idx.invlists.get_ids(i),int(s[i])).copy() for i in range(4096)])
x=np.array(np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin',dtype='<f4',mode='r',offset=8,shape=(10000000,200)),copy=True)
res=faiss.StandardGpuResources();res.setTempMemory(256*1024*1024);cfg=faiss.GpuIndexFlatConfig();cfg.device=0;flat=faiss.GpuIndexFlatIP(res,200,cfg);flat.add(x)
gt=[];scores=[]
for lo in range(0,len(q),128):
 d,i=flat.search(q[lo:lo+128],10);gt.append(i);scores.append(d);print('gt',lo,flush=True)
np.savez('test2048.npz',queries=q,query_ids=qids,gt=np.concatenate(gt),gt_scores=np.concatenate(scores),centroids=idx.quantizer.reconstruct_n(0,4096),sizes=s,offsets=off,ids=ids)
Path('data_manifest.json').write_text(json.dumps(dict(query_source='query.test.8M.fbin',query_ids=qids.tolist(),query_sha256=hashlib.sha256(q.tobytes()).hexdigest(),index_sha256=hashlib.sha256((R/'ivf4096_pq40.faiss').read_bytes()).hexdigest(),base='base.10M.fbin',metric='IP',ground_truth='GPU exhaustive FP32 against same 10M base; generated offline',content_dedup_against_prior_train_validation_test=True),indent=2))
