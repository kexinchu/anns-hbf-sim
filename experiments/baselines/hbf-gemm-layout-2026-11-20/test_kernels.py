import ctypes as C,json,os
from pathlib import Path
import numpy as np,cupy as cp
DEST=Path('/home/kec23008/hbf-gemm-layout-2026-11-20')
class A(C.Structure):
 _fields_=[(n,C.c_void_p) for n in ['x','q','scores','vals','out','sizes','off','ids','tasks','pd','qp','sp','count','pairs','ms','ns']]+[('B',C.c_int)]
def ptr(x):return None if x is None else x.data.ptr
def bind(path):
 z=C.CDLL(str(path));z.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p];return z
base=bind('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so');base.set_carveout(50);new=bind(DEST/os.environ.get('TEST_LIB','libasync.so'))
rng=np.random.default_rng(441);shapes=[(1,1),(33,129),(65,257)];m=np.zeros(4096,np.int32);n=m.copy()
for l,(mm,nn) in enumerate(shapes):m[l]=mm;n[l]=nn
oq=np.r_[0,np.cumsum(m)].astype(np.int64);ox=np.r_[0,np.cumsum(n)].astype(np.int64);oscore=np.r_[0,np.cumsum(m.astype(np.int64)*n)].astype(np.int64);tasks=np.r_[0,np.cumsum(((m+63)//64).astype(np.int64)*((n+127)//128))].astype(np.int64)
qh=rng.normal(size=(int(oq[-1]),200)).astype(np.float32);xh=rng.normal(size=(int(ox[-1]),200)).astype(np.float32)
q=cp.asarray(qh);x=cp.asarray(xh);ms=cp.asarray(m);ns=cp.asarray(n);S=cp.asarray(n.astype(np.int64));O=cp.asarray(ox);QP=cp.asarray(oq);SP=cp.asarray(oscore);T=cp.asarray(tasks);scores=cp.full(int(oscore[-1]),np.nan,cp.float32)
a=A(*[ptr(z) for z in [x,q,scores,None,None,S,O,None,T,None,QP,SP,ms,None,ms,ns]],2048);stream=cp.cuda.get_current_stream().ptr
assert base.launch(1,0,int(tasks[-1]),C.byref(a),stream)==0;expected=cp.asnumpy(scores);checks=[]
for v in range(int(os.environ.get('NUM_VARIANTS','6'))):
 for rep in range(3):
  scores.fill(np.nan);assert new.launch(v,0,int(tasks[-1]),C.byref(a),stream)==0;got=cp.asnumpy(scores);assert np.all(np.isfinite(got));err=float(np.max(np.abs(got-expected)));assert np.array_equal(got,expected),(v,err);checks.append(dict(variant=v,repeat=rep,max_abs_error=err,bitwise_equal=True))
DEST.joinpath(os.environ.get('TEST_OUT','kernel_correctness.json')).write_text(json.dumps(dict(shapes=shapes,checks=checks),indent=2));print('PASS',len(checks),'bitwise distance comparisons',flush=True)
