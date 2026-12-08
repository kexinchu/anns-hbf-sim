import os,time,json,hashlib
from pathlib import Path
import numpy as np,cupy as cp,rmm
from cuvs.neighbors import cagra
from cuvs.common import Resources
# One full 10M graph, built once and frozen for every execution-mode comparison.
r=Resources();p=Path('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin')
x=cp.asarray(np.memmap(p,dtype='<f4',mode='r',offset=8,shape=(10000000,200)))
print('dataset ready',flush=True);t=time.monotonic()
index=cagra.build(cagra.IndexParams(metric='inner_product',graph_degree=64,intermediate_graph_degree=128,build_algo='nn_descent',nn_descent_niter=20),x,resources=r);r.sync()
print('built',time.monotonic()-t,flush=True)
g=cp.asarray(index.graph);print('graph',g.shape,g.dtype,flush=True)
# Save only graph; reuse original FP32 dataset on later runs.
a=cp.asnumpy(g);a.tofile('graph.u32');print('saved graph',flush=True)
inputs=Path('/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs')
v=np.load(inputs/'validation_queries.npz');vg=np.load(inputs/'validation_gt.npz');z=np.load('/home/kec23008/hbf-gpu-endtoend-2026-11-19/test2048.npz')
for prefix,q,gt in [('validation',v['queries'],vg['ids']),('test',z['queries'],z['gt'])]:
 q.astype(np.float32).tofile(prefix+'.f32');gt.astype(np.int64).tofile(prefix+'_gt.i64')
Path('manifest.json').write_text(json.dumps(dict(n=10000000,dim=200,metric='inner_product',degree=64,intermediate_degree=128,build_algo='nn_descent',build_seconds=time.monotonic()-t,graph_sha256=hashlib.sha256(a.tobytes()).hexdigest(),test_query_sha256=hashlib.sha256(z['queries'].tobytes()).hexdigest(),cuvs='26.02.00',scope='Full10M CAGRA index frozen across all controls; build is offline, new index relative to previous IVF experiments.'),indent=2))
