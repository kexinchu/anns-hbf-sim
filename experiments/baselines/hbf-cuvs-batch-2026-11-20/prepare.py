from pathlib import Path
import numpy as np,json,hashlib
P=Path('/home/kec23008/hbf-cuvs-batch-2026-11-20');R=Path('/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs')
old=np.load('/home/kec23008/hbf-cutlass-2026-11-19/test2048.npz')
source=np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/query.test.8M.fbin',dtype='<f4',mode='r',offset=8,shape=(8000000,200))
seen=set()
for name in ['train_queries.npz','validation_queries.npz','test_queries.npz']:
 seen.update(x.tobytes() for x in np.load(R/name)['queries'])
selected=list(map(int,old['query_ids']));seen.update(x.tobytes() for x in old['queries'])
for i in range(10000,50000):
 key=source[i].tobytes()
 if key not in seen:selected.append(i);seen.add(key)
 if len(selected)==4096:break
assert len(selected)==4096
qids=np.array(selected,np.int64);q=np.ascontiguousarray(source[qids])
gtfile='/home/kec23008/ANNS-Data/Text2Image10M/test.gt.8M.bin'
g=np.memmap(gtfile,dtype='<u4',mode='r',offset=8,shape=(8000000,100));gt=np.array(g[qids,:10],dtype=np.int64)
assert np.array_equal(q[:2048],old['queries'])
assert all(set(a)==set(b) for a,b in zip(gt[:2048],old['gt']))
np.savez(P/'queries4096.npz',queries=q,query_ids=qids,gt=gt)
P.joinpath('data_manifest.json').write_text(json.dumps(dict(query_ids=selected,queries_sha256=hashlib.sha256(q.tobytes()).hexdigest(),gt_sha256=hashlib.sha256(gt.tobytes()).hexdigest(),gt_source=gtfile,old_gt_first2048_set_agreement=1.0,content_dedup_against_prior_train_validation_test=True,index_source='/home/kec23008/hbf-cutlass-2026-11-19/test2048.npz',protocol='Each B partitions the same ordered pool of 4096 unique held-out queries; no duplicated queries to fill larger batches.'),indent=2))
print('PREPARED',q.shape,flush=True)
