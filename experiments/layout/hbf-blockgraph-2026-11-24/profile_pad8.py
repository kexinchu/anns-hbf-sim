import numpy as np,cupy as cp
import search_tensor as s
q=np.load(s.P/'queries.npy')
s.run(q[:8],L=32,W=8,mode='blockpq',r=1)
cp.cuda.runtime.profilerStart()
a,z=s.run(q[:64],L=128,W=8,mode='blockpq',r=1)
cp.cuda.runtime.profilerStop()
print({k:v for k,v in z.items() if k not in ('phases','rounds')})
