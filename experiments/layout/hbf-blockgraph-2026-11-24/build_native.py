import socket,time,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
from cuvs.neighbors import cagra
from cuvs.common import Resources
P=Path(__file__).resolve().parent;raw=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype='f4',mode='r',shape=(25_000_000,200))[:10000000];x=cp.asarray(raw);r=Resources();t=time.time()
params=cagra.IndexParams(metric='inner_product',graph_degree=32,intermediate_graph_degree=128,build_algo='nn_descent',nn_descent_niter=20,compression=cagra.CompressionParams(pq_bits=8,pq_dim=50,vq_n_centers=1024))
try:
 idx=cagra.build(params,x,resources=r);r.sync();print('NATIVE COMPRESSED BUILT',time.time()-t,flush=True);cagra.save(str(P/'native_compressed.idx'),idx);(P/'native_build.json').write_text(json.dumps(dict(complete=True,metric='inner_product',degree=32,pq_dim=50,pq_bits=8,seconds=time.time()-t)))
except Exception as e:
 (P/'native_build.json').write_text(json.dumps(dict(complete=False,error=repr(e))));raise
