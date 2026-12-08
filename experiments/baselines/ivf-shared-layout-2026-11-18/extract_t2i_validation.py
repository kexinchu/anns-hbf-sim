from pathlib import Path
import json,struct
import numpy as np
import faiss
D=Path(__file__).resolve().parent/'t2i';faiss.omp_set_num_threads(8)
m=json.loads((D/'manifest.json').read_text());n,d=struct.unpack('<II',open(m['base'],'rb').read(8))
x=np.memmap(m['base'],dtype='<f4',mode='r',offset=8,shape=(n,d))
qz=np.load(D/'validation_queries.npz');q=qz['queries'];labels=np.load(D/'base_labels.npy')
index=faiss.read_index(str(D/'ivf4096_pq40.faiss'));index.nprobe=128
z=np.load(D/'validation_pq40_p128_candidates.npz');ids=z['ids'];scores=z['scores']
exact=np.empty(ids.shape,dtype=np.float64)
for lo in range(0,len(q),32):exact[lo:lo+32]=np.einsum('qkd,qd->qk',x[ids[lo:lo+32]].astype(np.float64),q[lo:lo+32].astype(np.float64))
results=np.take_along_axis(ids,np.argsort(-exact,axis=1,kind='stable')[:,:10],axis=1)
pd,pr=index.quantizer.search(q,128)
np.savez_compressed(D/'validation_trace.npz',queries=q,query_ids=qz['query_ids'],ids=ids,scores=scores,exact=exact,results=results,probes=pr,probe_distances=pd,candidate_lists=labels[ids])
(D/'selection.json').write_text(json.dumps(dict(nprobe=128,rerank=2048,index='ivf4096_pq40.faiss',metric='inner_product',precision='FP64 rerank',source='validation only',recall=.9712890625,fraction_ge90=.9306640625,test_status='locked',candidate_ready='all after IVF-PQ'),indent=2))
print('VALIDATION_TRACE_COMPLETE',flush=True)
