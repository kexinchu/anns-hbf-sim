# Train two 4-bit residual PQ stages, four coordinates per subquantizer.
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path.home()/'hbf-anns-gate1-20261112'))
from gpu_gate import matrix,D
x=matrix(D/'train.fbin');rng=np.random.default_rng(113)
z=x[np.sort(rng.choice(len(x),8192,replace=False))].reshape(-1,128,4).copy()
def encode(a,c):
 return (np.square(a[:,:,None,:]-c[None,:,:,:]).sum(3)).argmin(2)
books=[]
for stage in range(2):
 c=z[rng.choice(len(z),16,replace=False)].transpose(1,0,2).copy()
 for it in range(8):
  idx=encode(z,c)
  for k in range(16):
   mask=idx==k;cnt=mask.sum(0)
   c[:,k]=np.where(cnt[:,None]>0,(z*mask[:,:,None]).sum(0)/cnt[:,None].clip(1),c[:,k])
 idx=encode(z,c);z-=c[np.arange(128),idx];books.append(c)
np.array(books,'f').tofile('books')
def codes(ids):
 a=x[ids].reshape(-1,128,4);h=encode(a,books[0]);v=books[0][np.arange(128),h];l=encode(a-v,books[1]);v=v.astype('d')+books[1][np.arange(128),l]
 e=np.nextafter(np.sqrt(np.square(a-v).sum((1,2))).astype('f'),np.float32(np.inf))
 pack=lambda b:(b[:,::2]+16*b[:,1::2]).astype('B')
 return pack(h),pack(l),e
ids=np.unique(np.concatenate([np.fromfile(f'{s}{w}.ids','i') for s in ('tune','test') for w in (16,32)]))
pages=np.unique(ids//60)
with open('suffix.pages','wb') as f:
 for p in pages:
  i=np.minimum(p*60+np.arange(60),len(x)-1);_,l,e=codes(i)
  b=np.zeros(4096,'B');v=b[:4080].reshape(60,68);v[:,:64]=l;v[:,64:]=e.view('B').reshape(-1,4);f.seek(int(p)*4096);f.write(b)
for s in ('tune','test'):
 for w in (16,32):
  i=np.fromfile(f'{s}{w}.ids','i');h=np.concatenate([codes(k)[0] for k in np.array_split(i,16)]);h.tofile(f'{s}{w}.hi')
print(len(pages),'suffix pages',flush=True)
