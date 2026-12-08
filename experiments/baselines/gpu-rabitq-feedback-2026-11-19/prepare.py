import numpy as np, cupy as cp,json,time
from pathlib import Path
p=Path('/home/kexin/gpu-rabitq-feedback-20261119'); data=Path('/home/kexin/GPU-CPU-ANNS/data')
x=np.memmap(data/'deep10m.fbin',dtype='float32',mode='r',offset=8,shape=(1000000,96))
q=np.memmap(data/'deep10m_heldout_queries.fbin',dtype='float32',mode='r',offset=8,shape=(30000,96))[200:712].copy()
q.tofile(p/'queries.f32'); g=cp.asarray(x); norms=cp.sum(g*g,axis=1); ans=[]; st=time.time()
for i in range(0,len(q),16):
 a=cp.asarray(q[i:i+16]); d=cp.sum(a*a,axis=1)[:,None]+norms[None,:]-2*a@g.T
 ix=cp.argpartition(d,100,axis=1)[:,:100].get()
 # refine 100 candidates using double precision; all-million selection was float32
 for j, ids in enumerate(ix):
  ds=np.sum((x[ids].astype('float64')-q[i+j].astype('float64'))**2,axis=1); ans.append(ids[np.argsort(ds)[:10]])
np.array(ans,dtype='uint32').tofile(p/'truth.u32')
(p/'data.json').write_text(json.dumps(dict(base='first 1M DEEP10M',dim=96,queries='heldout indices 200:712',gt='exhaustive float32 GPU L2 then float64 rerank top100',seconds=time.time()-st)))
print('PREPARED',len(ans),time.time()-st)
