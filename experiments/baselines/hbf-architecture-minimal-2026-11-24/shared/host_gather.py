"""Bounded CPU supply backend; does not claim or model HBF bandwidth."""
import ctypes
from pathlib import Path
import numpy as np

_lib=ctypes.CDLL(str(Path(__file__).with_name('libhost_gather.so')))
_lib.gather_pages.argtypes=[ctypes.c_void_p,ctypes.c_int64,ctypes.c_void_p,ctypes.c_int64,ctypes.c_void_p,ctypes.c_int]
_lib.gather_pages.restype=ctypes.c_int

def gather_pages(source,pages,out,workers=6):
    pages=np.ascontiguousarray(pages,dtype=np.int64)
    assert source.dtype==np.float32 and source.flags.c_contiguous and source.ndim==2 and source.shape[1]==1024
    assert out.dtype==np.float32 and out.flags.c_contiguous and out.shape==(len(pages),1024)
    if not len(pages):return
    rc=_lib.gather_pages(ctypes.c_void_p(source.ctypes.data),source.shape[0],ctypes.c_void_p(pages.ctypes.data),len(pages),ctypes.c_void_p(out.ctypes.data),workers)
    if rc:raise RuntimeError(f'full-page gather failed: {rc}')

if __name__=='__main__':
    import hashlib,json,time
    rng=np.random.default_rng(20261124);src=rng.standard_normal((4096,1024),dtype=np.float32)
    results=[]
    for mode,pp in [('sequential',np.arange(4096)),('random',rng.integers(0,4096,4096)),('runs',np.r_[np.arange(500,1500),np.arange(0,500),np.arange(3000,4096)])]:
        for workers in [1,6]:
            out=np.empty((len(pp),1024),np.float32);t=time.perf_counter();gather_pages(src,pp,out,workers)
            assert np.array_equal(out,src[pp]);results.append(dict(case=mode,workers=workers,bytes=out.nbytes,seconds=time.perf_counter()-t,sha256=hashlib.sha256(out.tobytes()).hexdigest()))
    bad=np.empty((1,1024),np.float32)
    for badpage in [-1,4096]:
        try:gather_pages(src,[badpage],bad)
        except RuntimeError:pass
        else:raise AssertionError('bounds violation accepted')
    print(json.dumps(dict(complete=True,exact_copy_tests=results,bounds_checks=2,scope='CPU copy correctness and small smoke only'),indent=2))
