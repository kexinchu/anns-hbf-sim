import ctypes as C,json
from pathlib import Path
import numpy as np,cupy as cp
ROOT=Path('/home/kec23008/hbf-shape-topk-2026-11-20')
class A(C.Structure):
 _fields_=[(n,C.c_void_p) for n in ['x','q','scores','vals','out','sizes','off','ids','tasks','pd','qp','sp','count','pairs','ms','ns']]+[('B',C.c_int)]
sel=C.CDLL(str(ROOT/'libselection.so'));sel.select_new.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
def ptr(x):return None if x is None else x.data.ptr
rng=np.random.default_rng(147);tested=[]
for n in [1,9,10,31,32,33,100,1023,1024,1025,2049]:
 for kind in ['random','ties','signed_zero']:
  h=rng.normal(size=(4,n)).astype('float32')
  if kind=='ties':h=np.round(h)
  if kind=='signed_zero':h[:]=0;h[:,::2]=-0.
  scores=cp.asarray(h);S=cp.zeros(4096,cp.int64);S[0]=n;O=cp.zeros(4096,cp.int64);ID=cp.arange(n,dtype=cp.int64);count=cp.zeros(4096,cp.int32);count[0]=4;ns=S.astype(cp.int32);ms=count;sp=cp.zeros(4097,cp.int64);pairs=cp.zeros((4096,4),cp.int32);pairs[0]=cp.arange(4,dtype=cp.int32);tiles=(n+1023)//1024;pd=cp.arange(5,dtype=cp.int64)*tiles
  for mode in [0,1,2,3]:
   tasks=cp.full(4097,tiles*(4 if mode in [1,2] else 1),cp.int64);tasks[0]=0;vals=cp.empty((4,tiles,10),cp.float32);out=cp.empty((4,tiles,10),cp.int64)
   a=A(*[ptr(x) for x in [None,None,scores,vals,out,S,O,ID,tasks,pd,None,sp,count,pairs,ms,ns]],4)
   status=sel.select_new(mode,int(tasks[-1].get()),C.byref(a),cp.cuda.get_current_stream().ptr);assert status==0
   result=cp.asnumpy(out);v=cp.asnumpy(vals)
   for row in range(4):
    for t in range(tiles):
     lo=t*1024;hi=min(n,lo+1024);expected=np.lexsort((np.arange(lo,hi),-h[row,lo:hi]))[:10]+lo;k=len(expected)
     assert np.array_equal(result[row,t,:k],expected),(n,kind,mode,row,t,result[row,t,:k],expected)
     assert np.array_equal(v[row,t,:k],h[row,expected]),(n,kind,mode,'values')
     assert np.all(result[row,t,k:]==-1),(n,kind,mode,'padding')
   tested.append(dict(n=n,kind=kind,mode=mode))
ROOT.joinpath('selector_correctness.json').write_text(json.dumps(dict(passed=len(tested),cases=tested,scope='Finite FP32 values; signed zero, exact ties, short tails; stable ascending local-index tie break'),indent=2));print('PASS',len(tested),flush=True)
