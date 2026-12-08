from pathlib import Path
import numpy as np,cupy as cp,json
r=Path('/data/gpu-rabitq-feedback-highdim');e=Path('/home/kexin/gpu-rabitq-online-20261119')
x=np.memmap(r/'base.f32',dtype='float32',mode='r',shape=(1000000,960));q=np.fromfile(r/'queries.f32',dtype='float32').reshape(512,960);gt=np.fromfile(r/'truth.u32',dtype='uint32').reshape(512,10)
dx=cp.asarray(x);norm=(dx*dx).sum(axis=1)
for i in range(2):
 dq=cp.asarray(q[i]);ds=norm+(dq*dq).sum()-2*dx.dot(dq);idx=cp.asnumpy(cp.argsort(ds)[:10]);print('truth',i,idx.tolist(),gt[i].tolist(),flush=True)
 p=e/'gist_calibrate/p128_b32_t0_r0.ids';ids=np.fromfile(p,dtype=np.int64).reshape(64,10)[i];dist=np.fromfile(p.with_suffix('.dist'),dtype=np.float32).reshape(64,10)[i]
 exact=((x[ids].astype('float64')-q[i])**2).sum(axis=1)
 print('returned',ids.tolist(),'approx',dist.tolist(),'exact',exact.tolist(),flush=True)
