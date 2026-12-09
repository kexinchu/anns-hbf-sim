from pathlib import Path
import numpy as np,faiss,json,hashlib,time
R=Path(__file__).resolve().parent;D=R/'refine_inputs';z=np.load(D/'train_queries.npz');q=z['queries'];faiss.omp_set_num_threads(8)
i=faiss.read_index(str(D/'ivf4096_pq40.faiss'));res=faiss.StandardGpuResources();res.setTempMemory(512*1024**2);g=faiss.index_cpu_to_gpu(res,0,i);g.nprobe=256;ids=[];scores=[];times=[]
for lo in range(0,len(q),128):
 t=time.perf_counter();s,a=g.search(np.ascontiguousarray(q[lo:lo+128]),1024);times.append(time.perf_counter()-t);ids.append(a);scores.append(s)
 if lo%4096==0:print(lo,flush=True)
np.savez_compressed(R/'gpu_t2i_train_p256_r1024.npz',ids=np.concatenate(ids),scores=np.concatenate(scores),query_ids=z['query_ids'])
(R/'gpu_t2i_train_manifest.json').write_text(json.dumps(dict(queries=len(q),nprobe=256,rerank=1024,batch=128,source_query_file_sha256=hashlib.sha256((D/'train_queries.npz').read_bytes()).hexdigest(),index_sha256=hashlib.sha256((D/'ivf4096_pq40.faiss').read_bytes()).hexdigest(),search_seconds=sum(times),faiss=faiss.__version__,scope='Native GPU train-query candidate IDs only, no test queries, all ready after IVF-PQ, no raw rerank'),indent=2));print('COMPLETE',flush=True)
