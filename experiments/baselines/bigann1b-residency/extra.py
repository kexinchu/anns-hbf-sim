"""Screen native product residual and additive quantizers under the same tie-favorable oracle."""
from pathlib import Path
import faiss as f,numpy as np,json,time,traceback
r=Path('/data/bigann1b-gate')
while not (r/'screen.json').exists():
 if (r/'failure.log').exists():raise RuntimeError('input verification or primary worker failed')
 time.sleep(30)
x=np.memmap(r/'base.bin','u1','r',offset=8,shape=(10**9,128))
q=np.memmap(r/'query.bin','u1','r',offset=8,shape=(10000,128))
g=np.memmap(r/'gt.bin','<u4','r',offset=8,shape=(10000,100))
f.omp_set_num_threads(4)
train=x[np.random.default_rng(8317).integers(len(x),size=65536)].astype('f4')
for name in ['PRQ4x2x8','RQ8x8','LSQ8x8']:
 path=r/(name+'.json')
 if path.exists():continue
 try:
  idx=f.index_factory(128,name);idx.train(train);h=[]
  for lo in range(0,len(q),16):
   v=x[g[lo:lo+16]].reshape(-1,128).astype('f4');rec=idx.sa_decode(idx.sa_encode(v)).reshape(-1,100,128)
   d=np.square(rec-q[lo:lo+16,None]).sum(2);h.extend((np.argsort(d,axis=1,kind='stable')[:,:10]<10).sum(1).tolist())
   # A rigorous full-query-set upper bound even if every untested query scores 1.
   upper=(sum(h)+10*(len(q)-len(h)))/(10*len(q))
   if upper<.95:break
  path.write_text(json.dumps(dict(codec=name,queries=len(h),hits=h,code_bytes=idx.sa_code_size(),recall_upper_bound=upper)))
 except Exception:(r/(name+'.error')).write_text(traceback.format_exc())
