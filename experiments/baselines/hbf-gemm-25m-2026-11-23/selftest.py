import socket,os,json,gc
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,faiss,cupy as cp
P=Path(__file__).resolve().parent;T=P/'selftest';T.mkdir(exist_ok=True);N=1000000
base=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype='f4',mode='r',shape=(25000000,200))[:N]
d=np.load(P.parent/'hbf-cutlass-2026-11-19/test2048.npz');cent=d['centroids'];q=np.load(P.parent/'hbf-cuvs-batch-2026-11-20/queries4096.npz')['queries'][:128]
r=faiss.StandardGpuResources();r.setTempMemory(256*1024**2);c=faiss.GpuIndexFlatIP(r,200);c.add(cent);labels=np.concatenate([c.search(np.ascontiguousarray(x),1)[1][:,0] for x in np.array_split(base,10)]);ids=np.argsort(labels,kind='stable').astype('i8');sizes=np.bincount(labels,minlength=4096).astype('i8');off=np.r_[0,np.cumsum(sizes)[:-1]].astype('i8');packed=np.memmap('/dev/shm/hbf_gemm25m_selftest.f32',dtype='f4',mode='w+',shape=(N+512,200));packed[:N]=base[ids];packed[N:]=0;packed.flush()
np.savez(T/'index.npz',ids=ids,sizes=sizes,offsets=off,centroids=cent,queries=q)
f=faiss.GpuIndexFlatIP(r,200);f.add(np.ascontiguousarray(base));dd,gg=f.search(q,10);np.savez(T/'gt25m.npz',ids=gg,scores=dd);(T/'prepare_complete.json').write_text(json.dumps(dict(N=N,packed=str(packed.filename))));del c,f,r;gc.collect()
namespace={'__file__':str(T/'benchmark.py'),'__name__':'test'};s=(P/'benchmark.py').read_text().replace("BASE=P.parent;prep=","BASE=P.parent.parent;prep=");exec(s,namespace)
try:
 a,z=namespace['run'](q,save='test128');b1,_=namespace['run'](q[:64]);b2,_=namespace['run'](q[64:]);assert np.array_equal(np.sort(a,axis=1),np.sort(np.concatenate([b1,b2]),axis=1))
 # Independent CPU IVF-flat search with the exact same memberships and centroids.
 ix=faiss.IndexIVFFlat(faiss.IndexFlatIP(200),200,4096,faiss.METRIC_INNER_PRODUCT);ix.quantizer.add(cent);ix.is_trained=True;ix.nprobe=256;faiss.omp_set_num_threads(8);ix.add(np.ascontiguousarray(base));_,reference=ix.search(q,10)
 assert np.array_equal(np.sort(a,axis=1),np.sort(reference,axis=1))
 print('SELFTEST PASS',z['gpu_compute_ms'],z['wall_ms'],flush=True);(T/'passed.json').write_text(json.dumps(dict(passed=True,queries=128,independent_cpu_ivf_match=True,batch_split_match=True)))
finally:namespace['stop'].set();namespace['thread'].join()
