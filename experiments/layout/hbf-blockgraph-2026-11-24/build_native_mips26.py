import socket,time,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
from cuvs.neighbors import cagra
from cuvs.common import Resources
P=Path(__file__).resolve().parent;raw=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype='f4',mode='r',shape=(25_000_000,200))[:10000000];t=time.time();mx=0.
for lo in range(0,len(raw),100000):mx=max(mx,float(np.sum(raw[lo:lo+100000]**2,axis=1).max()))
M=mx+1e-5;x=cp.zeros((10000000,208),'f4')
for lo in range(0,len(raw),100000):
 z=cp.asarray(raw[lo:lo+100000]);x[lo:lo+len(z),:200]=z;x[lo:lo+len(z),200]=cp.sqrt(cp.maximum(M-cp.sum(z*z,axis=1),0))
r=Resources();print('MIPS READY',M,flush=True)
idx=cagra.build(cagra.IndexParams(metric='sqeuclidean',graph_degree=32,intermediate_graph_degree=128,build_algo='nn_descent',nn_descent_niter=20,compression=cagra.CompressionParams(pq_bits=8,pq_dim=26,vq_n_centers=1024)),x,resources=r);r.sync();print('COMPRESSED BUILT',time.time()-t,flush=True);cagra.save(str(P/'native_mips26.idx'),idx);(P/'native_mips26_build.json').write_text(json.dumps(dict(complete=True,M=M,dim=208,original_metric='inner_product',transformed_metric='sqeuclidean',identity='||[q,0]-[x,sqrt(M-||x||^2)]||^2=||q||^2+M-2q.x',degree=32,pq_dim=26,pq_bits=8,seconds=time.time()-t)));print('NATIVE COMPLETE',flush=True)
