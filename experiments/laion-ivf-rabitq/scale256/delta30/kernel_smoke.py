"""Native select parity and online ticket witness on a live four-query microbatch."""
import argparse
import ctypes as C
import os
import tempfile
from pathlib import Path
from time import perf_counter_ns
import cupy as cp
import numpy as np
from run import native,check
from stream30.prefix import CompactIndex
from kernel import NativeDelta

p=argparse.ArgumentParser()
p.add_argument('--compact',action='store_true')
args=p.parse_args()
q=np.load('build/laion-ivf/graph-v1/query.npy')[:4]
path=Path('build/laion-ivf/scale/data/30m.short.bin')
n=NativeDelta(4,audit=True,small=args.compact)
if args.compact:
    idx=CompactIndex(path)
    out=Path(tempfile.gettempdir())/f'delta-smoke-{os.getpid()}.bin'
    idx.write(out,q)
    path=out
h=C.c_void_p()
lib=native(n.library)
check(lib,lib.ivf_open(bytes(path),0,C.byref(h)))
gq=cp.asarray(q)
ids=cp.empty((4,512),'i8')
scores=cp.empty((4,512),'f4')
for flag in (False,True):
    n.begin(flag)
    ts=perf_counter_ns()
    check(lib,lib.ivf_search(h,480,4,512,gq.data.ptr,ids.data.ptr,scores.data.ptr))
    got=ids.get()
    te=perf_counter_ns()
    pages,ready=n.end()
    if not flag:
        orig=got
        orig_d=scores.get()
    else:
        print('unique cold pages',len(pages),'range',pages.min(),pages.max(),'time span us',(ready.min()-ts)/1000,(ready.max()-ts)/1000,(te-ts)/1000,'eligible',n.state[1:5].get())
        assert np.all((ready>=ts)&(ready<=te)) and len(np.unique(pages))==len(pages)
        assert np.all(n.last['score']<n.gate)
        assert np.all(pages==7500000+n.last['pid']//8)
        frac=[len(set(a)&set(b))/512 for a,b in zip(orig,got)]
        print('matching native IDs',frac,'max score err',np.abs(np.sort(orig_d,axis=1)-np.sort(scores.get(),axis=1)).max())
        assert min(frac)>=511/512
lib.ivf_close(h)
if args.compact:out.unlink()
