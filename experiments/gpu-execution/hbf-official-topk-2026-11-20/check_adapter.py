import ctypes as C,json
from pathlib import Path
import numpy as np,cupy as cp
OUT=Path('/home/kec23008/hbf-official-topk-2026-11-20')
class A(C.Structure):
 _fields_=[(n,C.c_void_p) for n in ['x','q','scores','vals','out','sizes','off','ids','tasks','pd','qp','sp','count','pairs','ms','ns']]+[('B',C.c_int)]
lib=C.CDLL(str(OUT/'libdirect.so'));lib.direct_select.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
def ptr(z):return None if z is None else z.data.ptr
rng=np.random.default_rng(819);passed=[];B=5
for n in [9,31,33,513,1023,1025,2049]:
 for kind in ['random','ties']:
  h=rng.normal(size=(B,n)).astype('float32');h=np.round(h) if kind=='ties' else h
  scores=cp.asarray(h);S=cp.zeros(4096,cp.int64);S[0]=n;ns=S.astype(cp.int32);count=cp.zeros(4096,cp.int32);count[0]=B;O=cp.zeros(4096,cp.int64);sp=cp.zeros(4097,cp.int64);ID=cp.arange(n,dtype=cp.int64);pairs=cp.zeros((4096,B),cp.int32);pairs[0]=cp.arange(B,dtype=cp.int32)
  for chunk in [512,1024,0]:
   tiles=(n+chunk-1)//chunk if chunk else 1;pd=cp.arange(B+1,dtype=cp.int64)*tiles
   for mode in range(8):
    rp=1 if mode==6 else (8 if mode>=5 else 4);nt=((B+rp-1)//rp)*tiles;tasks=cp.full(4097,nt,cp.int64);tasks[0]=0;vals=cp.empty((B,tiles,10),cp.float32);out=cp.empty((B,tiles,10),cp.int64)
    a=A(*[ptr(z) for z in [None,None,scores,vals,out,S,O,ID,tasks,pd,None,sp,count,pairs,count,ns]],B)
    assert lib.direct_select(mode,chunk,nt,C.byref(a),cp.cuda.get_current_stream().ptr)==0
    v=cp.asnumpy(vals);ans=cp.asnumpy(out)
    for row in range(B):
     for t in range(tiles):
      lo=t*chunk if chunk else 0;hi=min(n,lo+chunk) if chunk else n;k=min(10,hi-lo);ix=ans[row,t,:k];expected=np.sort(h[row,lo:hi])[::-1][:k]
      assert len(set(ix))==k and np.all((ix>=lo)&(ix<hi)),(n,kind,mode,chunk,'indices',ix)
      assert np.array_equal(np.sort(v[row,t,:k])[::-1],expected),(n,kind,mode,chunk,'scores')
      assert np.array_equal(v[row,t,:k],h[row,ix]),(n,kind,mode,chunk,'payload')
    passed.append(dict(n=n,kind=kind,chunk=chunk,mode=mode))
(OUT/'adapter_checks.json').write_text(json.dumps(dict(passed=len(passed),cases=passed,scope='Finite scores; valid min(k,n) outputs; ties checked by values and unique correct IDs, not a library-independent tie ordering'),indent=2));print('PASS',len(passed),flush=True)
