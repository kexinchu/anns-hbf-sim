import numpy as np,struct
from pathlib import Path
D=Path('/mnt/nvme-pg/gc-anns-kec23008/ordinary-baselines-20261105/data')
G=Path('/home/kec23008/hbf-anns-gate1-20261112')
def read(p):
 with p.open('rb') as f: shape=struct.unpack('<II',f.read(8))
 return np.memmap(p,'<f4','r',8,shape=shape)
x=read(D/'train.fbin')
for split in ['tune','test']:
 z=np.load(G/f'candidates-rabitq7-p1024-{split}.npz')
 ids=z['ids'][:,:32]; qs=read(D/f'{split}.fbin')
 lo=[];exact=[]
 for q,row in zip(qs,ids):
  a=x[row].astype(float); scale=(abs(a).max(1)/127).astype('f4')
  dec=np.rint(a/scale[:,None]).clip(-127,127).astype('i1')*scale[:,None].astype(float)
  err=np.nextafter(np.linalg.norm(a-dec,axis=1).astype('f4'),np.float32(np.inf))
  lower=np.maximum(0,np.linalg.norm(q-dec,axis=1)-err-1e-10)**2
  d=((a-q)**2).sum(1); assert (lower<=d+1e-10).all()
  lo.append(lower);exact.append(d)
 np.savez_compressed(f'/tmp/hbf-choice-{split}.npz',ids=ids,approx=z['scores'][:,:32],lower=lo,exact=exact)
