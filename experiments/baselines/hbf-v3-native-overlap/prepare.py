from pathlib import Path
import ctypes as C, json,time,struct,sys
import numpy as np
G=Path.home()/'hbf-anns-gate1-20261112'
sys.path.insert(0,str(G))
from gpu_gate import matrix,D,OLD
lib=C.CDLL(str(OLD/'libcuvs_bridge.so'))
F=C.POINTER(C.c_float); I=C.POINTER(C.c_int64)
lib.cuvs_budget_begin.argtypes=[C.c_size_t];assert lib.cuvs_budget_begin(12*1024**3)==0
lib.cuvs_open.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_int,C.c_int];lib.cuvs_open.restype=C.c_void_p
lib.cuvs_search.argtypes=[C.c_void_p,F,C.c_int,C.c_int,C.c_int,C.c_int,I,F];lib.cuvs_close.argtypes=[C.c_void_p]
x=matrix(D/'train.fbin');times=[]
for bits,R in [(7,16),(4,32)]:
 p=lib.cuvs_open(b'rabitq',str(G/f'rabitq{bits}.cuvs').encode(),512,128,R);assert p
 for split in ('tune','test'):
  q=np.array(matrix(D/f'{split}.fbin')[:128]);q.tofile(f'{split}.q')
  gt=matrix(D/f'{split}-gt.bin','<u4')[:len(q)]
  for mode in (0,2):
   for B in (1,16,128):
    ids=np.empty((len(q),R),'int64'); ds=np.empty_like(ids,dtype='f')
    def run():
     t=time.perf_counter()
     for j in range(0,len(q),B):
      assert lib.cuvs_search(p,q[j:].ctypes.data_as(F),B,R,1024,mode,ids[j:].ctypes.data_as(I),ds[j:].ctypes.data_as(F))==0
     return time.perf_counter()-t
    run();ms=[run()*1000 for _ in range(3)]
    ids=np.take_along_axis(ids,ds.argsort(axis=1),axis=1)
    exact=((x[ids].astype(float)-q[:,None,:])**2).sum(2)
    kth=((x[gt[:,9]].astype(float)-q)**2).sum(1)
    rec=np.minimum(10,(exact<=kth[:,None]+1e-10).sum(1)).mean()/10
    times.append(dict(split=split,R=R,B=B,mode=mode,ms=ms,recall=rec))
    if mode==2 and B==128:
     ids.astype('i').tofile(f'{split}{R}.ids')
     np.save(f'{split}{R}.truth.npy',np.take_along_axis(ids,np.lexsort((ids,exact),axis=1)[:,:10],axis=1))
 lib.cuvs_close(p);print('native',R,flush=True)
Path('native.json').write_text(json.dumps(times))
# Shared per-vector step, 4-bit coarse/4-bit residual nibbles, fine reconstruction error.
# Materialize only the union of pages accessed; sparse file offsets reflect full corpus geometry.
ids=np.unique(np.concatenate([np.fromfile(f'{s}{w}.ids','i') for s in ('tune','test') for w in (16,32)]))
pg=np.unique(ids//15)
with open('suffix.pages','wb') as fp:
 for begin in range(0,len(pg),256):
  pages=pg[begin:begin+256];ii=pages[:,None]*15+np.arange(15)
  a=x[np.minimum(ii,len(x)-1)].astype(float);sc=(np.maximum(abs(a).max(2),1e-20)/127).astype('f')
  u=(np.rint(a/sc[:,:,None]).clip(-127,127).astype('i2')+128).astype('B')
  err=np.nextafter(np.linalg.norm(a-(u.astype('d')-128)*sc[:,:,None],axis=2).astype('f'),np.float32(np.inf))
  pack=(u[:,:,::2]&15)|((u[:,:,1::2]&15)<<4)
  buf=np.zeros((len(pages),4096),'B');v=buf[:,:3900].reshape(-1,15,260);v[:,:,:256]=pack;v[:,:,256:]=err.view('B').reshape(-1,15,4)
  for page,data in zip(pages,buf):fp.seek(int(page)*4096);fp.write(data)
for s in ('tune','test'):
 for w in (16,32):
  ii=np.fromfile(f'{s}{w}.ids','i');a=x[ii].astype(float);sc=(np.maximum(abs(a).max(1),1e-20)/127).astype('f');u=(np.rint(a/sc[:,None]).clip(-127,127).astype('i2')+128).astype('B')>>4
  ((u[:,::2])|(u[:,1::2]<<4)).tofile(f'{s}{w}.hi');sc.tofile(f'{s}{w}.scale')
print('ready',len(pg),flush=True)
