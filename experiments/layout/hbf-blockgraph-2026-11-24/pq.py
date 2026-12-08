import socket,time,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,faiss
P=Path(__file__).resolve().parent;x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype='f4',mode='r',shape=(25_000_000,200))[:10000000];faiss.omp_set_num_threads(16);t=time.time();rng=np.random.default_rng(20261124);train=np.ascontiguousarray(x[rng.choice(len(x),100000,replace=False)]);pq=faiss.ProductQuantizer(200,25,8);pq.cp.niter=20;pq.train(train);np.save(P/'pq_centroids.npy',faiss.vector_to_array(pq.centroids).reshape(25,256,8));print('PQ TRAINED',time.time()-t,flush=True)
codes=np.memmap(P/'pq_codes.u8',dtype='u1',mode='w+',shape=(len(x),25))
for lo in range(0,len(x),100000):
 codes[lo:lo+100000]=pq.compute_codes(np.ascontiguousarray(x[lo:lo+100000]))
 if lo%1000000==0:print('PQ ENCODE',lo,flush=True)
codes.flush();(P/'pq_complete.json').write_text(json.dumps(dict(complete=True,bytes=len(x)*25,seconds=time.time()-t,scope='Shared fixed PQ25x8 routing codes for point and block graphs; BF16 final distances; trained only on database vectors')));print('PQ COMPLETE',flush=True)
