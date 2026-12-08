import numpy as np,faiss,json,hashlib
from pathlib import Path
faiss.omp_set_num_threads(8)
r=Path('/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs')
seen=set()
for f in ['train_queries.npz','validation_queries.npz','test_queries.npz']:
    seen.update(x.tobytes() for x in np.load(r/f)['queries'])
seen.update(x.tobytes() for x in np.load('/home/kec23008/hbf-gpu-endtoend-2026-11-19/test2048.npz')['queries'])
source=np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/query.test.8M.fbin',dtype='<f4',mode='r',offset=8,shape=(8000000,200))
selected=[]
for i in range(30000,50000):
    key=source[i].tobytes()
    if key not in seen:selected.append(i);seen.add(key)
    if len(selected)==2048:break
assert len(selected)==2048
q=np.array(source[selected],copy=True)
x=np.array(np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin',dtype='<f4',mode='r',offset=8,shape=(10000000,200)),copy=True)
res=faiss.StandardGpuResources();res.setTempMemory(256*1024*1024)
cfg=faiss.GpuIndexFlatConfig();cfg.device=0
flat=faiss.GpuIndexFlatIP(res,200,cfg);flat.add(x)
gt=[]
for lo in range(0,len(q),128):
    d,i=flat.search(q[lo:lo+128],10);gt.append(i);print('gt',lo,flush=True)
q.astype(np.float32).tofile('test.f32');np.concatenate(gt).astype(np.int64).tofile('test_gt.i64')
Path('confirmation_manifest.json').write_text(json.dumps(dict(query_ids=selected,query_sha256=hashlib.sha256(q.tobytes()).hexdigest(),deduplicated_against='prior train, validation, test, previous 2048 cohort and itself',ground_truth='exhaustive FP32 GPU flat IP on frozen full10M base',frozen_search=dict(algo=1,itopk=256,width=1),reason='B32 itop128 failed preliminary test recall; all final configs now share validation-qualified itop256,width1; these confirmation queries were not used for tuning'),indent=2))
